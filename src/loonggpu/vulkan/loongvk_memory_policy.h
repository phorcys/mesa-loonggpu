/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#ifndef LOONGVK_MEMORY_POLICY_H
#define LOONGVK_MEMORY_POLICY_H

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan_core.h>

struct loong_winsys_info;

/* Host-visible memory: which CPU-side cache maintenance contract applies.
 *
 * The memory types a driver publishes are a promise, and for a host-visible
 * allocation there are only two promises the kernel can keep:
 *
 *   - the mapping is uncached/write-combined, so no CPU cache ever holds the
 *     data and no flush or invalidate is needed (Vulkan counts uncached
 *     memory as HOST_COHERENT).  That holds only if the kernel honours the
 *     write-combined request: on LoongArch drm_arch_can_wc_memory() is false
 *     and loonggpu_object.c masks LOONGGPU_GEM_CREATE_CPU_GTT_USWC off, so
 *     the request alone proves nothing.
 *   - the mapping is cached and the platform keeps it coherent for DMA, which
 *     is what the kernel's dma-coherent contract for the device has to say.
 *
 * Anything else needs symmetric flush/invalidate with real cache maintenance,
 * which this driver does not implement; it refuses to publish such a type
 * rather than advertising HOST_COHERENT for a mapping nobody maintains.
 * GPU-side visibility and ordering is a separate contract and is not implied
 * by this profile.
 */
enum loongvk_memory_profile {
   /* No verified contract for this platform: publish no host-visible type. */
   LOONGVK_MEMORY_UNKNOWN = 0,
   /* Host-visible GTT is mapped write-combined/uncached: coherent, but not
    * cached. */
   LOONGVK_MEMORY_COHERENT_WC,
   /* Host-visible GTT is cached and platform DMA is coherent. */
   LOONGVK_MEMORY_COHERENT_CACHED,
};

/* Extra winsys allocation flags requested by the policy. */
#define LOONGVK_MEMORY_ALLOC_USWC (1u << 0)

struct loongvk_memory_policy {
   enum loongvk_memory_profile profile;
   /* Where the choice comes from; NULL when the profile is UNKNOWN. */
   const char *source;
};

/* The decision rule; pure so it can be exercised without a device. */
enum loongvk_memory_profile
loongvk_memory_profile_from_facts(bool kernel_wc_available,
                                  bool platform_dma_coherent);

/* VkMemoryPropertyFlags of the single host-visible type this profile may
 * publish; 0 means "publish none". */
VkMemoryPropertyFlags
loongvk_memory_host_visible_flags(enum loongvk_memory_profile profile);

/* True when the profile promises that no CPU cache maintenance is required. */
bool
loongvk_memory_profile_is_coherent(enum loongvk_memory_profile profile);

/* Allocation flags (LOONGVK_MEMORY_ALLOC_*) for an allocation of this shape. */
unsigned
loongvk_memory_alloc_flags(enum loongvk_memory_profile profile,
                           bool host_visible, bool device_local);

struct loongvk_memory_policy
loongvk_memory_policy_resolve(const struct loong_winsys_info *info);

#endif
