/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LOONG_DRM_PUBLIC_H
#define LOONG_DRM_PUBLIC_H

struct loong_winsys;
struct pipe_screen;
struct pipe_screen_config;

struct loong_winsys *loong_drm_winsys_create(int fd);
struct pipe_screen *
loong_drm_screen_create(int fd, const struct pipe_screen_config *config);

#endif
