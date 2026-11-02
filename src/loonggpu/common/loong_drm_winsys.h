/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_DRM_WINSYS_H
#define LOONG_DRM_WINSYS_H

struct loong_winsys;

struct loong_winsys *loong_drm_winsys_create(int fd);

#endif
