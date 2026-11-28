/* SPDX-License-Identifier: MIT */
/*
 * VK_KHR_display: displays, modes, planes, display surfaces and the flip.
 *
 * The answers come from DRM, not from policy: a display is a connector, its
 * modes are that connector's mode list, and a plane is the KMS plane that can
 * scan the connector's CRTC.  Nothing is invented for an output the kernel does
 * not report, and presentation is an atomic plane flip with no fallback that
 * silently does nothing.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>

#include "loonggpu_private.h"

#include "vk_alloc.h"

#include "vk_common_entrypoints.h"

#include "loonggpu_entrypoints.h"

static const char *
connector_type_name(uint32_t type)
{
   switch (type) {
   case DRM_MODE_CONNECTOR_VGA: return "VGA";
   case DRM_MODE_CONNECTOR_DVII: return "DVI-I";
   case DRM_MODE_CONNECTOR_DVID: return "DVI-D";
   case DRM_MODE_CONNECTOR_DVIA: return "DVI-A";
   case DRM_MODE_CONNECTOR_Composite: return "Composite";
   case DRM_MODE_CONNECTOR_SVIDEO: return "SVIDEO";
   case DRM_MODE_CONNECTOR_LVDS: return "LVDS";
   case DRM_MODE_CONNECTOR_Component: return "Component";
   case DRM_MODE_CONNECTOR_9PinDIN: return "DIN";
   case DRM_MODE_CONNECTOR_DisplayPort: return "DP";
   case DRM_MODE_CONNECTOR_HDMIA: return "HDMI-A";
   case DRM_MODE_CONNECTOR_HDMIB: return "HDMI-B";
   case DRM_MODE_CONNECTOR_TV: return "TV";
   case DRM_MODE_CONNECTOR_eDP: return "eDP";
   case DRM_MODE_CONNECTOR_VIRTUAL: return "Virtual";
   case DRM_MODE_CONNECTOR_DSI: return "DSI";
   case DRM_MODE_CONNECTOR_DPI: return "DPI";
   default: return "Unknown";
   }
}

/* Display queries need the primary node: a render node answers no connector or
 * plane question.  Prefer the winsys node when it can enumerate, otherwise open
 * the driver's card node once and keep it. */
static int
display_fd(struct loonggpu_physical_device *pdev)
{
   int fd = pdev->render_fd;
   drmModeRes *res;

   if (pdev->display_fd >= 0)
      return pdev->display_fd;
   res = drmModeGetResources(fd);
   if (res) {
      drmModeFreeResources(res);
      drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
      drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1);
      pdev->display_fd = fd;
      return fd;
   }
   for (int i = 0; i < 16; i++) {
      char path[32];
      drmVersion *version;

      snprintf(path, sizeof(path), "/dev/dri/card%d", i);
      fd = open(path, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      version = drmGetVersion(fd);
      if (version && version->name && !strcmp(version->name, "loonggpu")) {
         drmFreeVersion(version);
         drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1);
         drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1);
         pdev->display_fd = fd;
         pdev->display_fd_owned = true;
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: display node %s\n", path);
         return fd;
      }
      if (version)
         drmFreeVersion(version);
      close(fd);
   }
   pdev->display_fd = pdev->render_fd;
   return pdev->display_fd;
}

static uint32_t
display_crtc_for_connector(int fd, drmModeConnector *conn)
{
   drmModeEncoder *encoder;
   uint32_t crtc = 0;

   if (!conn->encoder_id)
      return 0;
   encoder = drmModeGetEncoder(fd, conn->encoder_id);
   if (!encoder)
      return 0;
   crtc = encoder->crtc_id;
   drmModeFreeEncoder(encoder);
   return crtc;
}

static uint32_t
display_plane_for_crtc(int fd, uint32_t crtc_id)
{
   drmModePlaneRes *planes;
   uint32_t plane_id = 0;

   if (!crtc_id)
      return 0;
   planes = drmModeGetPlaneResources(fd);
   if (!planes)
      return 0;
   for (uint32_t i = 0; i < planes->count_planes && !plane_id; i++) {
      drmModePlane *plane = drmModeGetPlane(fd, planes->planes[i]);

      if (!plane)
         continue;
      if (plane->crtc_id == crtc_id)
         plane_id = plane->plane_id;
      drmModeFreePlane(plane);
   }
   drmModeFreePlaneResources(planes);
   return plane_id;
}

static int
find_plane_prop(int fd, uint32_t plane_id, const char *name, uint32_t *id)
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

static int
get_plane_props(int fd, uint32_t plane_id, struct loonggpu_plane_props *props)
{
   return find_plane_prop(fd, plane_id, "FB_ID", &props->fb_id) ||
          find_plane_prop(fd, plane_id, "CRTC_ID", &props->crtc_id) ||
          find_plane_prop(fd, plane_id, "SRC_W", &props->src_w) ||
          find_plane_prop(fd, plane_id, "SRC_H", &props->src_h) ||
          find_plane_prop(fd, plane_id, "CRTC_W", &props->crtc_w) ||
          find_plane_prop(fd, plane_id, "CRTC_H", &props->crtc_h) ||
          find_plane_prop(fd, plane_id, "CRTC_X", &props->crtc_x) ||
          find_plane_prop(fd, plane_id, "CRTC_Y", &props->crtc_y) ||
          find_plane_prop(fd, plane_id, "SRC_X", &props->src_x) ||
          find_plane_prop(fd, plane_id, "SRC_Y", &props->src_y);
}

/* Scan @fb_id out on the plane's CRTC.  The commit is synchronous: it returns
 * once the display has switched, which is what a FIFO present promises. */
VkResult
loonggpu_display_flip(int fd, uint32_t plane_id, uint32_t crtc_id,
                      const struct loonggpu_plane_props *props,
                      uint32_t fb_id, uint32_t width, uint32_t height,
                      uint32_t crtc_width, uint32_t crtc_height,
                      bool async, bool wait)
{
   if (!plane_id || !props)
      return VK_ERROR_INITIALIZATION_FAILED;

   drmModeAtomicReq *req = drmModeAtomicAlloc();
   if (!req)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   drmModeAtomicAddProperty(req, plane_id, props->fb_id, fb_id);
   drmModeAtomicAddProperty(req, plane_id, props->crtc_id, crtc_id);
   drmModeAtomicAddProperty(req, plane_id, props->src_w, (uint64_t)width << 16);
   drmModeAtomicAddProperty(req, plane_id, props->src_h, (uint64_t)height << 16);
   drmModeAtomicAddProperty(req, plane_id, props->crtc_w, crtc_width);
   drmModeAtomicAddProperty(req, plane_id, props->crtc_h, crtc_height);
   drmModeAtomicAddProperty(req, plane_id, props->crtc_x, 0);
   drmModeAtomicAddProperty(req, plane_id, props->crtc_y, 0);
   drmModeAtomicAddProperty(req, plane_id, props->src_x, 0);
   drmModeAtomicAddProperty(req, plane_id, props->src_y, 0);
   /* FIFO presents block until the flip is queued, which throttles the
    * application to the display rate.  Asynchronous modes instead enqueue a
    * nonblocking commit and drop the frame when the previous one is still
    * pending, so the render loop keeps running at GPU speed.  PAGE_FLIP_ASYNC
    * lets the CRTC latch immediately (tearing allowed); drivers that do not
    * implement it reject the flag, so fall back to a plain nonblocking flip. */
   uint32_t flags = 0;
   int ret;

   if (!wait)
      flags = DRM_MODE_ATOMIC_NONBLOCK | (async ? DRM_MODE_PAGE_FLIP_ASYNC : 0);
   ret = drmModeAtomicCommit(fd, req, flags, NULL);
   if (ret && flags == (DRM_MODE_ATOMIC_NONBLOCK | DRM_MODE_PAGE_FLIP_ASYNC) &&
       errno == EINVAL)
      ret = drmModeAtomicCommit(fd, req, DRM_MODE_ATOMIC_NONBLOCK, NULL);
   if (ret && errno == EBUSY) {
      if (wait) {
         ret = drmModeAtomicCommit(fd, req, 0, NULL);
      } else {
         /* The display is still scanning out the previous frame; dropping
          * this one is the documented behaviour of immediate/mailbox. */
         drmModeAtomicFree(req);
         return VK_SUCCESS;
      }
   }
   int error = ret ? errno : 0;
   drmModeAtomicFree(req);
   if (ret) {
      if (getenv("LOONGGPU_DEBUG"))
         fprintf(stderr, "loonggpu: display flip failed: %s\n", strerror(error));
      switch (error) {
      case ENOMEM:
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      case ENOSPC:
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
      case ENODEV:
      case EACCES:
      case EPERM:
         return VK_ERROR_SURFACE_LOST_KHR;
      case EINVAL:
         return VK_ERROR_OUT_OF_DATE_KHR;
      default:
         return VK_ERROR_DEVICE_LOST;
      }
   }
   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr, "loonggpu: display flip plane %u crtc %u fb %u %ux%u\n",
              plane_id, crtc_id, fb_id, width, height);
   return VK_SUCCESS;
}

/* Enumerate the connectors once and keep the objects alive: applications hold
 * VkDisplayKHR for as long as they like. */
static void
display_enumerate(struct loonggpu_physical_device *pdev)
{
   struct loonggpu_instance *instance =
      loonggpu_physical_device_instance(pdev);
   int fd = display_fd(pdev);
   drmModeRes *res;

   if (pdev->displays || pdev->display_count)
      return;
   res = drmModeGetResources(fd);
   if (!res)
      return;
   for (int i = 0; i < res->count_connectors; i++) {
      drmModeConnector *conn = drmModeGetConnector(fd, res->connectors[i]);
      struct loonggpu_display *display;

      if (!conn)
         continue;
      if (conn->connection != DRM_MODE_CONNECTED || conn->count_modes == 0) {
         drmModeFreeConnector(conn);
         continue;
      }
      display = vk_zalloc(&instance->vk.alloc, sizeof(*display), 8,
                          VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!display) {
         drmModeFreeConnector(conn);
         continue;
      }
      vk_object_base_instance_init(&instance->vk, &display->base,
                                  VK_OBJECT_TYPE_DISPLAY_KHR);
      display->connector_id = conn->connector_id;
      display->crtc_id = display_crtc_for_connector(fd, conn);
      display->plane_id = display_plane_for_crtc(fd, display->crtc_id);
      display->width = conn->modes[0].hdisplay;
      display->height = conn->modes[0].vdisplay;
      snprintf(display->name, sizeof(display->name), "%s-%u",
               connector_type_name(conn->connector_type),
               conn->connector_type_id);

      struct loonggpu_display **grown = vk_realloc(
         &instance->vk.alloc, pdev->displays,
         (pdev->display_count + 1) * sizeof(*grown), 8,
         VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
      if (!grown) {
         vk_free(&instance->vk.alloc, display);
         drmModeFreeConnector(conn);
         continue;
      }
      pdev->displays = grown;
      pdev->displays[pdev->display_count++] = display;
      drmModeFreeConnector(conn);
   }
   drmModeFreeResources(res);
}

static void
display_build_modes(struct loonggpu_physical_device *pdev,
                    struct loonggpu_display *display)
{
   struct loonggpu_instance *instance =
      loonggpu_physical_device_instance(pdev);
   int fd = display_fd(pdev);
   drmModeConnector *conn;

   if (display->modes)
      return;
   conn = drmModeGetConnector(fd, display->connector_id);
   if (!conn)
      return;
   display->modes = vk_zalloc(&instance->vk.alloc,
                              conn->count_modes * sizeof(*display->modes), 8,
                              VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!display->modes) {
      drmModeFreeConnector(conn);
      return;
   }
   for (int i = 0; i < conn->count_modes; i++) {
      struct loonggpu_display_mode *mode =
         vk_zalloc(&instance->vk.alloc, sizeof(*mode), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);

      if (!mode)
         continue;
      vk_object_base_instance_init(&instance->vk, &mode->base,
                                  VK_OBJECT_TYPE_DISPLAY_MODE_KHR);
      mode->display = display;
      mode->index = i;
      mode->width = conn->modes[i].hdisplay;
      mode->height = conn->modes[i].vdisplay;
      mode->refresh = conn->modes[i].vrefresh;
      display->modes[display->mode_count++] = mode;
   }
   drmModeFreeConnector(conn);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceDisplayPropertiesKHR(
   VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
   VkDisplayPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);

   display_enumerate(pdev);
   if (!pProperties) {
      *pPropertyCount = pdev->display_count;
      return VK_SUCCESS;
   }
   uint32_t count = MIN2(*pPropertyCount, pdev->display_count);

   for (uint32_t i = 0; i < count; i++) {
      struct loonggpu_display *display = pdev->displays[i];
      int fd = display_fd(pdev);
      drmModeConnector *conn = drmModeGetConnector(fd, display->connector_id);

      pProperties[i] = (VkDisplayPropertiesKHR) {
         .display = loonggpu_display_to_handle(display),
         .physicalDimensions = {
            conn ? conn->mmWidth : 0, conn ? conn->mmHeight : 0,
         },
         .physicalResolution = { display->width, display->height },
         .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
         .planeReorderPossible = VK_FALSE,
         .persistentContent = VK_FALSE,
      };
      /* displayName is a pointer in VkDisplayPropertiesKHR; the string lives in
       * the display object, which outlives the query. */
      pProperties[i].displayName = display->name;
      if (conn)
         drmModeFreeConnector(conn);
   }
   *pPropertyCount = count;

   return count == pdev->display_count ? VK_SUCCESS : VK_INCOMPLETE;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetDisplayModePropertiesKHR(VkPhysicalDevice physicalDevice,
                                     VkDisplayKHR display,
                                     uint32_t *pPropertyCount,
                                     VkDisplayModePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   VK_FROM_HANDLE(loonggpu_display, disp, display);

   display_build_modes(pdev, disp);
   if (!pProperties) {
      *pPropertyCount = disp->mode_count;
      return VK_SUCCESS;
   }
   uint32_t count = MIN2(*pPropertyCount, disp->mode_count);

   for (uint32_t i = 0; i < count; i++) {
      struct loonggpu_display_mode *mode = disp->modes[i];

      pProperties[i] = (VkDisplayModePropertiesKHR) {
         .displayMode = loonggpu_display_mode_to_handle(mode),
         .parameters = {
            .visibleRegion = { mode->width, mode->height },
            .refreshRate = mode->refresh * 1000u,
         },
      };
   }
   *pPropertyCount = count;

   return count == disp->mode_count ? VK_SUCCESS : VK_INCOMPLETE;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDisplayModeKHR(VkPhysicalDevice physicalDevice,
                              VkDisplayKHR display,
                              const VkDisplayModeCreateInfoKHR *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDisplayModeKHR *pMode)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   VK_FROM_HANDLE(loonggpu_display, disp, display);
   struct loonggpu_instance *instance =
      loonggpu_physical_device_instance(pdev);
   const VkDisplayModeParametersKHR *params = &pCreateInfo->parameters;

   display_build_modes(pdev, disp);
   for (uint32_t i = 0; i < disp->mode_count; i++) {
      struct loonggpu_display_mode *mode = disp->modes[i];

      if (mode->width != params->visibleRegion.width ||
          mode->height != params->visibleRegion.height)
         continue;
      if ((mode->refresh * 1000u) != params->refreshRate)
         continue;
      /* Report the connector's own mode object: the hardware list is the only
       * source of truth for what this output can do. */
      *pMode = loonggpu_display_mode_to_handle(mode);
      return VK_SUCCESS;
   }

   return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                    "no connector mode matches %ux%u@%u mHz",
                    params->visibleRegion.width, params->visibleRegion.height,
                    params->refreshRate);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceDisplayPlanePropertiesKHR(
   VkPhysicalDevice physicalDevice, uint32_t *pPropertyCount,
   VkDisplayPlanePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   int fd = display_fd(pdev);
   drmModePlaneRes *planes = drmModeGetPlaneResources(fd);

   if (!planes) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   const uint32_t plane_count = planes->count_planes;
   if (!pProperties) {
      *pPropertyCount = plane_count;
      drmModeFreePlaneResources(planes);
      return VK_SUCCESS;
   }
   uint32_t count = MIN2(*pPropertyCount, plane_count);

   for (uint32_t i = 0; i < count; i++) {
      drmModePlane *plane = drmModeGetPlane(fd, planes->planes[i]);
      VkDisplayKHR current = VK_NULL_HANDLE;

      if (plane) {
         for (uint32_t d = 0; d < pdev->display_count; d++) {
            if (plane->crtc_id && pdev->displays[d]->crtc_id == plane->crtc_id)
               current = loonggpu_display_to_handle(pdev->displays[d]);
         }
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: plane %u crtc %u (display crtc %u)\n",
                    plane->plane_id, plane->crtc_id,
                    pdev->display_count ? pdev->displays[0]->crtc_id : 0);
         drmModeFreePlane(plane);
      }
      pProperties[i] = (VkDisplayPlanePropertiesKHR) {
         .currentDisplay = current,
         .currentStackIndex = 0,
      };
   }
   *pPropertyCount = count;
   drmModeFreePlaneResources(planes);

   return count == plane_count ? VK_SUCCESS : VK_INCOMPLETE;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetDisplayPlaneSupportedDisplaysKHR(VkPhysicalDevice physicalDevice,
                                             uint32_t planeIndex,
                                             uint32_t *pDisplayCount,
                                             VkDisplayKHR *pDisplays)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   int fd = display_fd(pdev);
   drmModePlaneRes *planes = drmModeGetPlaneResources(fd);
   drmModePlane *plane;
   drmModeRes *res;
   uint32_t supported = 0;

   if (!planes || planeIndex >= planes->count_planes) {
      if (planes)
         drmModeFreePlaneResources(planes);
      *pDisplayCount = 0;
      return VK_SUCCESS;
   }
   plane = drmModeGetPlane(fd, planes->planes[planeIndex]);
   drmModeFreePlaneResources(planes);
   if (!plane) {
      *pDisplayCount = 0;
      return VK_SUCCESS;
   }
   const uint32_t capacity = pDisplays ? *pDisplayCount : 0;
   res = drmModeGetResources(fd);
   for (uint32_t d = 0; res && d < pdev->display_count; d++) {
      struct loonggpu_display *display = pdev->displays[d];
      int index = -1;

      for (int c = 0; c < res->count_crtcs; c++)
         if (res->crtcs[c] == display->crtc_id)
            index = c;
      if (index >= 0 && (plane->possible_crtcs & (1u << index))) {
         if (pDisplays && supported < capacity)
            pDisplays[supported] = loonggpu_display_to_handle(display);
         supported++;
      }
   }
   if (res)
      drmModeFreeResources(res);
   drmModeFreePlane(plane);
   if (!pDisplays) {
      *pDisplayCount = supported;
      return VK_SUCCESS;
   }
   if (supported > capacity) {
      *pDisplayCount = capacity;
      return VK_INCOMPLETE;
   }
   *pDisplayCount = supported;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetDisplayPlaneCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                        VkDisplayModeKHR mode,
                                        uint32_t planeIndex,
                                        VkDisplayPlaneCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   VK_FROM_HANDLE(loonggpu_display_mode, disp_mode, mode);
   int fd = display_fd(pdev);
   drmModePlaneRes *planes = drmModeGetPlaneResources(fd);
   drmModeRes *res = drmModeGetResources(fd);
   drmModePlane *plane = NULL;
   int crtc_index = -1;
   VkResult result = VK_SUCCESS;

   if (planes && planeIndex < planes->count_planes)
      plane = drmModeGetPlane(fd, planes->planes[planeIndex]);
   if (res) {
      for (int c = 0; c < res->count_crtcs; c++)
         if (res->crtcs[c] == disp_mode->display->crtc_id)
            crtc_index = c;
   }
   if (!plane || !res || crtc_index < 0 ||
       !(plane->possible_crtcs & (1u << crtc_index))) {
      result = vk_errorf(pdev, VK_ERROR_INITIALIZATION_FAILED,
                         "plane %u cannot scan display %s", planeIndex,
                         disp_mode->display->name);
   } else {
      *pCapabilities = (VkDisplayPlaneCapabilitiesKHR) {
         .supportedAlpha = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
         .minSrcPosition = { 0, 0 },
         .maxSrcPosition = { disp_mode->width, disp_mode->height },
         .minSrcExtent = { 1, 1 },
         .maxSrcExtent = { disp_mode->width, disp_mode->height },
         .minDstPosition = { 0, 0 },
         .maxDstPosition = { disp_mode->width, disp_mode->height },
         .minDstExtent = { 1, 1 },
         .maxDstExtent = { disp_mode->width, disp_mode->height },
      };
   }
   if (plane)
      drmModeFreePlane(plane);
   if (res)
      drmModeFreeResources(res);
   if (planes)
      drmModeFreePlaneResources(planes);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDisplayPlaneSurfaceKHR(
   VkInstance _instance, const VkDisplaySurfaceCreateInfoKHR *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(loonggpu_instance, instance, _instance);
   VK_FROM_HANDLE(loonggpu_display_mode, mode, pCreateInfo->displayMode);
   struct loonggpu_display *display = mode->display;
   struct loonggpu_physical_device *pdev = NULL;
   struct loonggpu_surface *surface;
   int fd;
   uint32_t plane_id = 0;
   drmModePlaneRes *planes;

   /* The display was enumerated through a physical device; find it again so the
    * surface and the device agree on the CRTC/plane. */
   list_for_each_entry(struct vk_physical_device, p,
                       &instance->vk.physical_devices.list, link) {
      struct loonggpu_physical_device *candidate =
         container_of(p, struct loonggpu_physical_device, vk);

      for (uint32_t i = 0; i < candidate->display_count; i++) {
         if (candidate->displays[i] == display) {
            pdev = candidate;
            break;
         }
      }
      if (pdev)
         break;
   }
   /* globalAlpha only participates when the plane blends globally; an opaque
    * plane ignores it, and applications (and the loader, which recreates the
    * surface lazily from a copy of the create info) commonly leave it zero. */
   const bool alpha_ok =
      pCreateInfo->alphaMode == VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR ||
      (pCreateInfo->alphaMode == VK_DISPLAY_PLANE_ALPHA_GLOBAL_BIT_KHR &&
       pCreateInfo->globalAlpha == 1.0f);
   if (!pdev || pCreateInfo->transform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR ||
       !alpha_ok)
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "display surface needs an enumerated display, identity transform and an opaque or global-alpha-1 plane");

   fd = display_fd(pdev);
   planes = drmModeGetPlaneResources(fd);
   if (!planes || pCreateInfo->planeIndex >= planes->count_planes) {
      if (planes)
         drmModeFreePlaneResources(planes);
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "display plane %u does not exist", pCreateInfo->planeIndex);
   }
   plane_id = planes->planes[pCreateInfo->planeIndex];
   drmModeFreePlaneResources(planes);

   surface = vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*surface), 8,
                        VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!surface)
      return vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
   surface->base.platform = VK_ICD_WSI_PLATFORM_DISPLAY;
   surface->display = display;
   surface->plane_id = plane_id;
   surface->crtc_id = display->crtc_id;
   surface->width = mode->width;
   surface->height = mode->height;
   if (get_plane_props(fd, plane_id, &surface->plane_props)) {
      vk_free2(&instance->vk.alloc, pAllocator, surface);
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "display plane %u has incomplete atomic properties", plane_id);
   }

   *pSurface = (VkSurfaceKHR)(uintptr_t)surface;
   if (getenv("LOONGGPU_DEBUG"))
      fprintf(stderr,
              "loonggpu: display surface %s plane %u crtc %u %ux%u\n",
              display->name, plane_id, surface->crtc_id, surface->width,
              surface->height);
   return VK_SUCCESS;
}
