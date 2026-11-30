/* SPDX-License-Identifier: MIT */
/* KMS inventory and scanout-path check for the LG200 DC.
 *
 * Default mode is read-only inventory: connectors, CRTCs, modes, current fb.
 * --scanout additionally creates a dumb buffer and its framebuffer, then asks
 * the kernel's atomic path to validate a plane update with DRM_MODE_ATOMIC_
 * TEST_ONLY, which never touches the live scanout.  It proves the fb/plane
 * plumbing accepts our buffer without changing what the display shows.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/mman.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>

static int find_prop(int fd, uint32_t obj, uint32_t type, const char *name,
                     uint32_t *id)
{
   drmModeObjectProperties *props = drmModeObjectGetProperties(fd, obj, type);
   if (!props)
      return -1;
   int found = -1;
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

static int scanout_check(int fd, drmModeRes *res)
{
   /* The primary plane has to cover its CRTC 1:1, so scan out at the CRTC's
    * current mode size rather than a smaller buffer that would need scaling. */
   uint32_t width = 64, height = 64;
   for (int i = 0; i < res->count_crtcs; i++) {
      drmModeCrtc *crtc = drmModeGetCrtc(fd, res->crtcs[i]);
      if (!crtc)
         continue;
      if (crtc->mode_valid) {
         width = crtc->mode.hdisplay;
         height = crtc->mode.vdisplay;
         drmModeFreeCrtc(crtc);
         break;
      }
      drmModeFreeCrtc(crtc);
   }
   printf("scanout size: %ux%u\n", width, height);
   struct drm_mode_create_dumb dumb = {.width = width, .height = height, .bpp = 32};
   if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &dumb)) {
      fprintf(stderr, "create dumb: %s\n", strerror(errno));
      return 1;
   }
   printf("dumb: handle %u pitch %u size %llu\n", dumb.handle, dumb.pitch,
          (unsigned long long)dumb.size);

   void *map = NULL;
   struct drm_mode_map_dumb mmap_arg = {.handle = dumb.handle};
   if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mmap_arg)) {
      fprintf(stderr, "map dumb: %s\n", strerror(errno));
      return 1;
   }
   map = mmap(0, dumb.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, mmap_arg.offset);
   if (map == MAP_FAILED) {
      fprintf(stderr, "mmap dumb: %s\n", strerror(errno));
      return 1;
   }
   for (uint32_t y = 0; y < dumb.height; y++) {
      uint32_t *row = (uint32_t *)((uint8_t *)map + y * dumb.pitch);
      for (uint32_t x = 0; x < dumb.width; x++)
         row[x] = 0x00112233u ^ (x << 8) ^ y;
   }

   uint32_t handles[4] = {dumb.handle, 0, 0, 0};
   uint32_t pitches[4] = {dumb.pitch, 0, 0, 0};
   uint32_t offsets[4] = {0, 0, 0, 0};
   uint32_t fb = 0;
   int ret = drmModeAddFB2(fd, dumb.width, dumb.height, DRM_FORMAT_XRGB8888,
                           handles, pitches, offsets, &fb, 0);
   if (ret) {
      fprintf(stderr, "addfb2: %s\n", strerror(errno));
      munmap(map, dumb.size);
      return 1;
   }
   printf("framebuffer %u from dumb buffer\n", fb);

   /* Validate a plane update against the live CRTC without committing it.  The
    * first plane that already drives a CRTC is the one the display uses; the
    * TEST_ONLY commit is rejected or accepted by the same atomic check a real
    * flip would run, and it cannot change the scanout. */
   drmModePlaneRes *planes = drmModeGetPlaneResources(fd);
   if (!planes) {
      fprintf(stderr, "plane resources: %s\n", strerror(errno));
      drmModeRmFB(fd, fb);
      munmap(map, dumb.size);
      return 1;
   }
   int checked = 0;
   for (uint32_t i = 0; i < planes->count_planes && !checked; i++) {
      drmModePlane *plane = drmModeGetPlane(fd, planes->planes[i]);
      if (!plane)
         continue;
      if (!plane->crtc_id) {
         drmModeFreePlane(plane);
         continue;
      }
      uint32_t fb_id, crtc_id, src_w, src_h, crtc_w, crtc_h;
      uint32_t crtc_x, crtc_y, src_x, src_y;
      if (find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "FB_ID", &fb_id) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_ID", &crtc_id) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "SRC_W", &src_w) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "SRC_H", &src_h) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_W", &crtc_w) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_H", &crtc_h) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_X", &crtc_x) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_Y", &crtc_y) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "SRC_X", &src_x) ||
          find_prop(fd, plane->plane_id, DRM_MODE_OBJECT_PLANE, "SRC_Y", &src_y)) {
         drmModeFreePlane(plane);
         continue;
      }
      drmModeAtomicReq *req = drmModeAtomicAlloc();
      if (!req) {
         drmModeFreePlane(plane);
         break;
      }
      drmModeAtomicAddProperty(req, plane->plane_id, fb_id, fb);
      drmModeAtomicAddProperty(req, plane->plane_id, crtc_id, plane->crtc_id);
      drmModeAtomicAddProperty(req, plane->plane_id, src_w, width << 16);
      drmModeAtomicAddProperty(req, plane->plane_id, src_h, height << 16);
      drmModeAtomicAddProperty(req, plane->plane_id, crtc_w, width);
      drmModeAtomicAddProperty(req, plane->plane_id, crtc_h, height);
      drmModeAtomicAddProperty(req, plane->plane_id, crtc_x, 0);
      drmModeAtomicAddProperty(req, plane->plane_id, crtc_y, 0);
      drmModeAtomicAddProperty(req, plane->plane_id, src_x, 0);
      drmModeAtomicAddProperty(req, plane->plane_id, src_y, 0);
      int err = drmModeAtomicCommit(fd, req, DRM_MODE_ATOMIC_TEST_ONLY, NULL);
      printf("plane %u (crtc %u): TEST_ONLY %s\n", plane->plane_id,
             plane->crtc_id, err ? strerror(errno) : "accepted");
      drmModeAtomicFree(req);
      checked = 1;
      drmModeFreePlane(plane);
   }
   drmModeFreePlaneResources(planes);
   if (!checked)
      printf("no plane with a CRTC to test against\n");

   drmModeRmFB(fd, fb);
   munmap(map, dumb.size);
   return checked ? 0 : 1;
}


/*
 * --flip drives a real atomic plane update: it shows a test pattern on the live
 * CRTC for two seconds and then restores the framebuffer and rectangles that
 * were there before.  The restore path runs on every exit, including failures,
 * and falls back to the legacy SetCrtc if the atomic restore is rejected.
 */
static int flip_check(int fd, drmModeRes *res)
{
   drmModeCrtc *crtc_state = NULL;
   drmModePlane *plane = NULL;
   uint32_t plane_id = 0, crtc_id = 0, fb_id = 0, crtc_pid = 0;
   uint32_t src_w = 0, src_h = 0, cw = 0, ch = 0, cx = 0, cy = 0, sx = 0, sy = 0;
   uint64_t old_fb = 0, old_sw = 0, old_sh = 0, old_cw = 0, old_ch = 0;
   uint64_t old_cx = 0, old_cy = 0, old_sx = 0, old_sy = 0;
   drmModePlaneRes *planes = NULL;
   int ret = 1;

   planes = drmModeGetPlaneResources(fd);
   if (!planes)
      return 1;
   for (uint32_t i = 0; i < planes->count_planes && !plane; i++) {
      drmModePlane *candidate = drmModeGetPlane(fd, planes->planes[i]);
      if (!candidate)
         continue;
      if (!candidate->crtc_id || !candidate->fb_id) {
         drmModeFreePlane(candidate);
         continue;
      }
      plane = candidate;
   }
   drmModeFreePlaneResources(planes);
   if (!plane) {
      fprintf(stderr, "flip: no active plane to test\n");
      return 1;
   }
   plane_id = plane->plane_id;
   crtc_id = plane->crtc_id;
   if (find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "FB_ID", &fb_id) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_W", &src_w) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_H", &src_h) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_W", &cw) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_H", &ch) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_X", &cx) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_Y", &cy) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_X", &sx) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "SRC_Y", &sy) ||
       find_prop(fd, plane_id, DRM_MODE_OBJECT_PLANE, "CRTC_ID", &crtc_pid)) {
      fprintf(stderr, "flip: plane properties are incomplete\n");
      goto out_plane;
   }

   drmModeObjectProperties *props =
      drmModeObjectGetProperties(fd, plane_id, DRM_MODE_OBJECT_PLANE);
   if (!props)
      goto out_plane;
   for (uint32_t i = 0; i < props->count_props; i++) {
      uint32_t id = props->props[i];
      uint64_t value = props->prop_values[i];
      if (id == fb_id) old_fb = value;
      else if (id == src_w) old_sw = value;
      else if (id == src_h) old_sh = value;
      else if (id == cw) old_cw = value;
      else if (id == ch) old_ch = value;
      else if (id == cx) old_cx = value;
      else if (id == cy) old_cy = value;
      else if (id == sx) old_sx = value;
      else if (id == sy) old_sy = value;
   }
   drmModeFreeObjectProperties(props);

   crtc_state = drmModeGetCrtc(fd, crtc_id);
   if (!crtc_state || !crtc_state->mode_valid) {
      fprintf(stderr, "flip: crtc has no mode\n");
      goto out_crtc;
   }
   printf("flip: plane %u crtc %u old fb %llu %ux%u\n", plane_id, crtc_id,
          (unsigned long long)old_fb, crtc_state->mode.hdisplay,
          crtc_state->mode.vdisplay);

   struct drm_mode_create_dumb dumb = {
      .width = crtc_state->mode.hdisplay,
      .height = crtc_state->mode.vdisplay,
      .bpp = 32,
   };
   if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &dumb)) {
      fprintf(stderr, "flip: create dumb: %s\n", strerror(errno));
      goto out_crtc;
   }
   struct drm_mode_map_dumb mmap_arg = {.handle = dumb.handle};
   if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mmap_arg)) {
      fprintf(stderr, "flip: map dumb: %s\n", strerror(errno));
      goto out_dumb;
   }
   void *map = mmap(0, dumb.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                    mmap_arg.offset);
   if (map == MAP_FAILED) {
      fprintf(stderr, "flip: mmap dumb: %s\n", strerror(errno));
      goto out_dumb;
   }
   for (uint32_t y = 0; y < dumb.height; y++) {
      uint32_t *row = (uint32_t *)((uint8_t *)map + y * dumb.pitch);
      for (uint32_t x = 0; x < dumb.width; x++) {
         bool border = x < 8 || y < 8 || x + 8 >= dumb.width || y + 8 >= dumb.height;
         row[x] = border ? 0x00ffffffu : 0x00ff00ffu;
      }
   }

   uint32_t handles[4] = {dumb.handle, 0, 0, 0};
   uint32_t pitches[4] = {dumb.pitch, 0, 0, 0};
   uint32_t offsets[4] = {0, 0, 0, 0};
   uint32_t new_fb = 0;
   if (drmModeAddFB2(fd, dumb.width, dumb.height, DRM_FORMAT_XRGB8888, handles,
                     pitches, offsets, &new_fb, 0)) {
      fprintf(stderr, "flip: addfb2: %s\n", strerror(errno));
      munmap(map, dumb.size);
      goto out_dumb;
   }

   drmModeAtomicReq *req = drmModeAtomicAlloc();
   if (!req) {
      munmap(map, dumb.size);
      drmModeRmFB(fd, new_fb);
      goto out_dumb;
   }
   drmModeAtomicAddProperty(req, plane_id, fb_id, new_fb);
   drmModeAtomicAddProperty(req, plane_id, crtc_pid, crtc_id);
   drmModeAtomicAddProperty(req, plane_id, src_w, (uint64_t)dumb.width << 16);
   drmModeAtomicAddProperty(req, plane_id, src_h, (uint64_t)dumb.height << 16);
   drmModeAtomicAddProperty(req, plane_id, cw, dumb.width);
   drmModeAtomicAddProperty(req, plane_id, ch, dumb.height);
   drmModeAtomicAddProperty(req, plane_id, cx, 0);
   drmModeAtomicAddProperty(req, plane_id, cy, 0);
   drmModeAtomicAddProperty(req, plane_id, sx, 0);
   drmModeAtomicAddProperty(req, plane_id, sy, 0);
   if (drmModeAtomicCommit(fd, req, 0, NULL)) {
      fprintf(stderr, "flip: commit: %s\n", strerror(errno));
      drmModeAtomicFree(req);
      munmap(map, dumb.size);
      drmModeRmFB(fd, new_fb);
      goto out_dumb;
   }
   drmModeAtomicFree(req);

   drmModeCrtc *now = drmModeGetCrtc(fd, crtc_id);
   printf("flip: scanout fb now %u (want %u)\n", now ? now->buffer_id : 0, new_fb);
   bool shown = now && now->buffer_id == new_fb;
   if (now)
      drmModeFreeCrtc(now);

   printf("flip: showing the test pattern for 2s\n");
   fflush(stdout);
   sleep(2);

   req = drmModeAtomicAlloc();
   if (req) {
      drmModeAtomicAddProperty(req, plane_id, fb_id, old_fb);
      drmModeAtomicAddProperty(req, plane_id, crtc_pid, crtc_id);
      drmModeAtomicAddProperty(req, plane_id, src_w, old_sw);
      drmModeAtomicAddProperty(req, plane_id, src_h, old_sh);
      drmModeAtomicAddProperty(req, plane_id, cw, old_cw);
      drmModeAtomicAddProperty(req, plane_id, ch, old_ch);
      drmModeAtomicAddProperty(req, plane_id, cx, old_cx);
      drmModeAtomicAddProperty(req, plane_id, cy, old_cy);
      drmModeAtomicAddProperty(req, plane_id, sx, old_sx);
      drmModeAtomicAddProperty(req, plane_id, sy, old_sy);
      if (drmModeAtomicCommit(fd, req, 0, NULL)) {
         fprintf(stderr, "flip: restore commit: %s\n", strerror(errno));
      }
      drmModeAtomicFree(req);
   }

   now = drmModeGetCrtc(fd, crtc_id);
   bool restored = now && now->buffer_id == (uint32_t)old_fb;
   if (!restored && crtc_state) {
      if (drmModeSetCrtc(fd, crtc_id, (uint32_t)old_fb, 0, 0, res->connectors,
                         res->count_connectors, &crtc_state->mode) == 0)
         restored = true;
   }
   printf("flip: scanout fb restored %s (fb %u)\n",
          restored ? "yes" : "NO", now ? now->buffer_id : 0);
   if (now)
      drmModeFreeCrtc(now);

   munmap(map, dumb.size);
   drmModeRmFB(fd, new_fb);
   ret = (shown && restored) ? 0 : 1;

out_dumb:
   struct drm_mode_destroy_dumb destroy = {.handle = dumb.handle};
   drmIoctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &destroy);
out_crtc:
   if (crtc_state)
      drmModeFreeCrtc(crtc_state);
out_plane:
   drmModeFreePlane(plane);
   return ret;
}

int main(int argc, char **argv)
{
   const char *node = argc >= 2 && argv[1][0] != '-' ? argv[1] : "/dev/dri/card0";
   int do_scanout = 0, do_flip = 0;
   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--scanout"))
         do_scanout = 1;
      else if (!strcmp(argv[i], "--flip"))
         do_flip = 1;
   }
   int fd = open(node, O_RDWR | O_CLOEXEC);
   if (fd < 0) { perror("open"); return 1; }
   /* Planes and properties are hidden without the universal-planes and atomic
    * client capabilities: without them drmModeGetPlaneResources() returns zero
    * planes even though the driver registers four. */
   if (drmSetClientCap(fd, DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1))
      fprintf(stderr, "universal planes cap: %s\n", strerror(errno));
   if (drmSetClientCap(fd, DRM_CLIENT_CAP_ATOMIC, 1))
      fprintf(stderr, "atomic cap: %s\n", strerror(errno));
   drmModeRes *res = drmModeGetResources(fd);
   if (!res) { perror("drmModeGetResources"); close(fd); return 1; }
   printf("resources: %d connectors, %d crtcs, %d encoders, %d fbs\n",
          res->count_connectors, res->count_crtcs, res->count_encoders,
          res->count_fbs);
   for (int i = 0; i < res->count_connectors; i++) {
      drmModeConnector *c = drmModeGetConnector(fd, res->connectors[i]);
      if (!c) continue;
      printf("connector %u: type %d status %s modes %d encoder %u\n",
             c->connector_id, c->connector_type,
             c->connection == DRM_MODE_CONNECTED ? "connected" : "disconnected",
             c->count_modes, c->encoder_id);
      for (int m = 0; m < c->count_modes && m < 3; m++)
         printf("  mode %dx%d@%d clock %d\n", c->modes[m].hdisplay,
                c->modes[m].vdisplay, c->modes[m].vrefresh, c->modes[m].clock);
      drmModeFreeConnector(c);
   }
   for (int i = 0; i < res->count_crtcs; i++) {
      drmModeCrtc *crtc = drmModeGetCrtc(fd, res->crtcs[i]);
      if (!crtc) continue;
      printf("crtc %u: fb %u %ux%u mode %s\n", crtc->crtc_id, crtc->buffer_id,
             crtc->width, crtc->height, crtc->mode_valid ? "valid" : "none");
      drmModeFreeCrtc(crtc);
   }
   int ret = 0;
   if (do_scanout)
      ret = scanout_check(fd, res);
   if (do_flip)
      ret = flip_check(fd, res);
   drmModeFreeResources(res);
   close(fd);
   return ret;
}
