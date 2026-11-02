/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Host shim for the host-visible memory policy.
 *
 * The pure policy functions are the production code of
 * loonggpu/vulkan/loongvk_memory_policy.c, included through production.inc.
 * This file supplies only the Vulkan flag values (stable ABI constants) and a
 * model of the winsys info the resolver matches on.  No DRM node, no device,
 * no GPU.
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The declarations of loongvk_memory_policy.h, restated so the shim needs no
 * Vulkan or winsys headers.  Keep them in step with that header: the policy
 * code included below is compiled against these. */
enum loongvk_memory_profile {
   LOONGVK_MEMORY_UNKNOWN = 0,
   LOONGVK_MEMORY_COHERENT_WC,
   LOONGVK_MEMORY_COHERENT_CACHED,
};

#define LOONGVK_MEMORY_ALLOC_USWC (1u << 0)

struct loongvk_memory_policy {
   enum loongvk_memory_profile profile;
   const char *source;
};

/* VkMemoryPropertyFlagBits values (stable ABI, not a model of policy). */
typedef uint32_t VkMemoryPropertyFlags;
#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT 0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT 0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT 0x00000008u

/* The only fields loongvk_memory_policy_resolve() reads. */
struct loong_winsys_info {
   char name[64];
   uint32_t drm_major;
   uint32_t drm_minor;
   uint32_t device_id;
   uint32_t family_id;
   uint32_t chip_rev;
   uint64_t vram_size;
   uint64_t gtt_size;
   uint64_t min_alignment;
   bool has_syncobj;
   bool has_timeline_syncobj;
   bool has_drm_compute_queue;
};

#include "production.inc"

static int failures;

static void check(bool ok, const char *name, const char *detail)
{
   printf("{\"case\":\"%s\",\"result\":\"%s\",\"detail\":\"%s\"}\n",
          name, ok ? "pass" : "fail", detail ? detail : "");
   if (!ok)
      failures++;
}

int main(void)
{
   struct loong_winsys_info info;

   /* The decision rule. */
   check(loongvk_memory_profile_from_facts(true, false) ==
            LOONGVK_MEMORY_COHERENT_WC,
         "T37-C1a-wc", "a kernel that honours write-combined yields the WC profile");
   check(loongvk_memory_profile_from_facts(true, true) ==
            LOONGVK_MEMORY_COHERENT_WC,
         "T37-C1b-wc-wins",
         "WC is preferred when both facts hold: it needs no cache maintenance");
   check(loongvk_memory_profile_from_facts(false, true) ==
            LOONGVK_MEMORY_COHERENT_CACHED,
         "T37-C1c-cached", "a coherent platform may use the cached profile");
   check(loongvk_memory_profile_from_facts(false, false) ==
            LOONGVK_MEMORY_UNKNOWN,
         "T37-C1d-unknown", "no fact means no profile");

   /* What each profile publishes. */
   {
      const VkMemoryPropertyFlags wc =
         loongvk_memory_host_visible_flags(LOONGVK_MEMORY_COHERENT_WC);
      const VkMemoryPropertyFlags cached =
         loongvk_memory_host_visible_flags(LOONGVK_MEMORY_COHERENT_CACHED);

      check((wc & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
               (wc & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
               !(wc & VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
            "T37-C2a-wc-flags", "WC type is host visible, coherent and not cached");
      check((cached & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
               (cached & VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
            "T37-C2b-cached-flags", "cached type keeps coherence and cachedness");
      check(loongvk_memory_host_visible_flags(LOONGVK_MEMORY_UNKNOWN) == 0,
            "T37-C2c-unknown-flags", "unknown profile publishes no host-visible type");
      check((wc | cached) & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            "T37-C2d-legal-coherent-type",
            "every published host-visible type is coherent, as Vulkan requires");
   }

   /* Coherence and allocation flags. */
   check(!loongvk_memory_profile_is_coherent(LOONGVK_MEMORY_UNKNOWN) &&
            loongvk_memory_profile_is_coherent(LOONGVK_MEMORY_COHERENT_WC) &&
            loongvk_memory_profile_is_coherent(LOONGVK_MEMORY_COHERENT_CACHED),
         "T37-C3a-coherent", "only the two resolved profiles claim coherence");

   check(loongvk_memory_alloc_flags(LOONGVK_MEMORY_COHERENT_WC, true, false) ==
            LOONGVK_MEMORY_ALLOC_USWC,
         "T37-C4a-uswc-host-gtt",
         "WC asks for the write-combined mapping on host-visible system memory");
   check(loongvk_memory_alloc_flags(LOONGVK_MEMORY_COHERENT_WC, true, true) == 0,
         "T37-C4b-uswc-not-vram", "no write-combined request for device-local memory");
   check(loongvk_memory_alloc_flags(LOONGVK_MEMORY_COHERENT_WC, false, false) == 0,
         "T37-C4c-uswc-not-hidden",
         "no write-combined request for a type the application cannot map");
   check(loongvk_memory_alloc_flags(LOONGVK_MEMORY_COHERENT_CACHED, true, false) == 0,
         "T37-C4d-cached-no-uswc", "the cached profile does not ask for WC");
   check(loongvk_memory_alloc_flags(LOONGVK_MEMORY_UNKNOWN, true, false) == 0,
         "T37-C4e-unknown-no-uswc", "an unknown profile asks for nothing");

   /* The resolver: no verified platform, so nothing resolves. */
   memset(&info, 0, sizeof(info));
   snprintf(info.name, sizeof(info.name), "%s", "LG200");
   info.device_id = 0x7a20;
   info.family_id = 1;
   info.gtt_size = 0x10000000;
   info.has_syncobj = true;
   {
      struct loongvk_memory_policy policy = loongvk_memory_policy_resolve(&info);

      check(policy.profile == LOONGVK_MEMORY_UNKNOWN && policy.source == NULL,
            "T37-C5a-resolve-unknown",
            "a platform with no verified profile resolves to UNKNOWN");
   }
   {
      struct loongvk_memory_policy policy = loongvk_memory_policy_resolve(NULL);

      check(policy.profile == LOONGVK_MEMORY_UNKNOWN && policy.source == NULL,
            "T37-C5b-resolve-null", "a missing info block resolves to UNKNOWN");
   }
   {
      struct loongvk_memory_policy policy = loongvk_memory_policy_resolve(&info);

      check(!loongvk_memory_profile_is_coherent(policy.profile) &&
               loongvk_memory_host_visible_flags(policy.profile) == 0,
            "T37-C5c-no-false-promise",
            "an unresolved profile may not publish a coherent host-visible type");
   }

   printf("{\"case\":\"T37\",\"result\":\"%s\",\"failures\":%d}\n",
          failures ? "fail" : "pass", failures);
   return failures ? 1 : 0;
}
