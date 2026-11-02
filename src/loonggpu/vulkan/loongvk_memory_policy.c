/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_memory_policy.h"

#include "loonggpu/common/loong_winsys.h"

/*
 * Platforms whose host-visible contract is established.
 *
 * This table is the only place allowed to declare a profile.  An arch name, an
 * environment variable or a comment is not a contract: an entry has to record
 * the mapping the kernel really installs (loonggpu_object.c masks
 * LOONGGPU_GEM_CREATE_CPU_GTT_USWC when drm_arch_can_wc_memory() is false) and
 * the platform's dma-coherent property.  A platform with no entry resolves to
 * LOONGVK_MEMORY_UNKNOWN, and the physical device is then not exposed.
 */
struct loongvk_verified_memory_profile {
   uint32_t device_id;
   uint32_t family_id;
   bool kernel_wc_available;
   bool platform_dma_coherent;
   const char *source;
};

static const struct loongvk_verified_memory_profile
loongvk_verified_memory_profiles[] = {
   /*
    * LG200 (asic 0x7a35, family 0x82) on LoongArch.
    *
    * kernel_wc_available = false: the kernel's LoongArch arm of
    * drm_arch_can_wc_memory() returns false (WUC lies outside the coherence
    * mechanism and is only valid for write-only regions), and
    * loonggpu_object.c masks LOONGGPU_GEM_CREATE_CPU_GTT_USWC off before the tt
    * is created, so a write-combined request does not grant a write-combined
    * mapping.  The kernel also has no per-device coherence attribute here
    * (CONFIG_ARCH_HAS_SYNC_DMA_FOR_* unselected).
    *
    * platform_dma_coherent = true: a cached GTT mapping is coherent in both
    * directions, CPU stores visible to the GPU and GPU stores visible to the
    * CPU.  Nothing in the stack performs cache maintenance on its behalf, so a
    * cached mapping is only usable when the platform keeps it coherent.
    */
   {0x7a35, 0x82, false, true,
    "T32: CPU<->GPU both directions coherent through a cached GTT mapping, 26/26 "
    "records with the sensitivity control firing (tests/vis/gpu-roundtrip, boot "
    "20261027T2255, module 093D6637840658099147F4E); kernel has no WC and no "
    "per-device coherence attribute"},
};

enum loongvk_memory_profile
loongvk_memory_profile_from_facts(bool kernel_wc_available,
                                  bool platform_dma_coherent)
{
   /* Write-combined/uncached: no CPU cache line ever holds the data, so it is
    * coherent by construction and must not be advertised as cached. */
   if (kernel_wc_available)
      return LOONGVK_MEMORY_COHERENT_WC;

   /* Cached: only coherent if the platform says DMA is coherent for this
    * device, because the kernel will not do cache maintenance on its behalf. */
   if (platform_dma_coherent)
      return LOONGVK_MEMORY_COHERENT_CACHED;

   return LOONGVK_MEMORY_UNKNOWN;
}

VkMemoryPropertyFlags
loongvk_memory_host_visible_flags(enum loongvk_memory_profile profile)
{
   switch (profile) {
   case LOONGVK_MEMORY_COHERENT_WC:
      return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   case LOONGVK_MEMORY_COHERENT_CACHED:
      return VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
             VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
   case LOONGVK_MEMORY_UNKNOWN:
   default:
      /* No host-visible type: Vulkan requires at least one HOST_VISIBLE |
       * HOST_COHERENT type, so a device with this profile must not be
       * published at all. */
      return 0;
   }
}

bool
loongvk_memory_profile_is_coherent(enum loongvk_memory_profile profile)
{
   return profile == LOONGVK_MEMORY_COHERENT_WC ||
          profile == LOONGVK_MEMORY_COHERENT_CACHED;
}

unsigned
loongvk_memory_alloc_flags(enum loongvk_memory_profile profile,
                           bool host_visible, bool device_local)
{
   /* Write-combined only makes sense for host-visible system memory.  Asking
    * for it on VRAM would be ignored by the kernel and, worse, would suggest a
    * CPU visibility the allocation does not have. */
   if (profile == LOONGVK_MEMORY_COHERENT_WC && host_visible && !device_local)
      return LOONGVK_MEMORY_ALLOC_USWC;

   return 0;
}

struct loongvk_memory_policy
loongvk_memory_policy_resolve(const struct loong_winsys_info *info)
{
   struct loongvk_memory_policy policy = {
      .profile = LOONGVK_MEMORY_UNKNOWN,
      .source = NULL,
   };

   if (!info)
      return policy;

   for (unsigned i = 0;
        i < sizeof(loongvk_verified_memory_profiles) /
               sizeof(loongvk_verified_memory_profiles[0]); i++) {
      const struct loongvk_verified_memory_profile *row =
         &loongvk_verified_memory_profiles[i];

      if (row->device_id != info->device_id || row->family_id != info->family_id)
         continue;

      policy.profile = loongvk_memory_profile_from_facts(
         row->kernel_wc_available, row->platform_dma_coherent);
      policy.source = policy.profile != LOONGVK_MEMORY_UNKNOWN ? row->source
                                                               : NULL;
      return policy;
   }

   return policy;
}
