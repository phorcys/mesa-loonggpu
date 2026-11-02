/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONGVK_CS_LIMITS_H
#define LOONGVK_CS_LIMITS_H

#include <stdbool.h>
#include <stdint.h>

#include "loongvk_kd.h"

/* Advertised compute limits (VkPhysicalDeviceLimits).  Kept in one header so
 * the physical-device table, the serialized-shader validation and the tests
 * cannot drift. */
/* 16 KiB: the window one workgroup is given.  It has to stay inside both what
 * the descriptor can name (granulated_shm_size) and what one aperture can
 * describe, so the two bounds live in loongvk_kd.h and are asserted against
 * here - a limit above either would advertise a window the launch cannot
 * encode, and the shader would address an LDS region nobody reserved. */
#define LOONGVK_MAX_COMPUTE_SHARED_MEMORY 16384u
#define LOONGVK_MAX_COMPUTE_WORKGROUP_Z 64u

_Static_assert(LOONGVK_MAX_COMPUTE_SHARED_MEMORY <=
                  LOONGVK_LDS_MAX_REPRESENTABLE,
               "the advertised LDS limit must be representable in rsrc0");
_Static_assert(LOONGVK_MAX_COMPUTE_SHARED_MEMORY <=
                  LOONGVK_LDS_APERTURE_BYTES,
               "the advertised LDS limit must fit inside one aperture");

uint32_t loongvk_max_compute_workgroup_invocations(void);

/* True when a compute launch fits the advertised limits.  Used both when the
 * driver reads a shader's execution mode and when it deserializes a cached
 * shader, where the values are untrusted input. */
bool loongvk_compute_launch_valid(const uint32_t local_size[3],
                                  uint32_t shared_size);

#endif
