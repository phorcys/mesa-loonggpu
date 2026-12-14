/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONGGPU_CS_LIMITS_H
#define LOONGGPU_CS_LIMITS_H

#include <stdbool.h>
#include <stdint.h>

#include "drm-uapi/loonggpu_drm.h"
#include "loonggpu_kd.h"

/* Advertised compute limits (VkPhysicalDeviceLimits).  Kept in one header so
 * the physical-device table, the serialized-shader validation and the tests
 * cannot drift. */
#define LOONGGPU_MAX_COMPUTE_SHARED_MEMORY LCO_ABI_VK_CS_LDS_BYTES
#define LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS 256u
#define LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS_512 512u
/* Logical invocations before nir_lower_workgroup_size. */
#define LOONGGPU_MAX_LOGICAL_INVOCATIONS 1024u
#define LOONGGPU_MAX_COMPUTE_WORKGROUP_Z 64u

static inline uint32_t
loonggpu_compute_max_invocations(uint64_t drm_features)
{
   return drm_features & DRM_LOONGGPU_FEATURE_COMPUTE_WORKGROUP_512
      ? LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS_512
      : LOONGGPU_MAX_COMPUTE_WORKGROUP_INVOCATIONS;
}

/* The limit must stay inside both what
 * the descriptor can name (granulated_shm_size) and what one aperture can
 * describe, so the two bounds live in loonggpu_kd.h and are asserted against
 * here - a limit above either would advertise a window the launch cannot
 * encode, and the shader would address an LDS region nobody reserved. */

_Static_assert(LOONGGPU_MAX_COMPUTE_SHARED_MEMORY <=
                  LOONGGPU_LDS_MAX_REPRESENTABLE,
               "the advertised LDS limit must be representable in rsrc0");
_Static_assert(LOONGGPU_MAX_COMPUTE_SHARED_MEMORY <=
                  LOONGGPU_LDS_APERTURE_BYTES,
               "the advertised LDS limit must fit inside one aperture");

/* True when a compute launch fits the advertised limits.  Used both when the
 * driver reads a shader's execution mode and when it deserializes a cached
 * shader, where the values are untrusted input. */
bool loonggpu_compute_launch_valid(const uint32_t local_size[3],
                                  uint32_t shared_size, uint32_t max_invocations);

#endif
