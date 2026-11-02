/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "loong_drm_public.h"

#include "loong/loong_screen.h"
#include "loonggpu/common/loong_drm_winsys.h"
#include "loonggpu/common/loong_winsys.h"

struct pipe_screen *
loong_drm_screen_create(int fd, const struct pipe_screen_config *config)
{
   (void)config;
   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   if (!ws)
      return NULL;

   struct pipe_screen *screen = loong_screen_create(ws);
   if (!screen)
      ws->destroy(ws);
   return screen;
}
