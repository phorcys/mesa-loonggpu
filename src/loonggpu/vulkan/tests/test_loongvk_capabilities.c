/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * T30/RV-27: the capability table must describe what is really advertised.
 *
 * These cases are cheap and offline, and they are the ones that keep the table
 * honest: an EXPERIMENTAL row without a gate would be advertised by default, an
 * UNIMPLEMENTED row that the environment can turn on is a lie, and a feature
 * query that does not follow its extension promises something that does not
 * exist.  loongvk_get_device_extensions() and loongvk_get_device_features() need
 * no device, so the last cases ask the driver what an application would see.
 */

#include "loonggpu/vulkan/loongvk_capabilities.h"
#include "loonggpu/vulkan/loongvk_private.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned failures;

unsigned loongvk_capabilities_tests(void);

#define CHECK(condition, message)                                           \
   do {                                                                      \
      if (!(condition)) {                                                    \
         fprintf(stderr, "FAIL: %s\n", message);                           \
         failures++;                                                         \
      }                                                                      \
   } while (0)

static void
clear_env(void)
{
   unsetenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL");
   unsetenv("LOONGVK_ENABLE_GRAPHICS_PIPELINE_LIBRARY");
   unsetenv("LOONGVK_ENABLE_SHADER_OBJECT");
   unsetenv("LOONGVK_ENABLE_SHADER_FMA");
   unsetenv("LOONGVK_CONFORMANCE");
}

unsigned
loongvk_capabilities_tests(void)
{
   failures = 0;

   /* C1: the table is self-consistent. */
   bool unique = true, gates_ok = true, notes_ok = true;

   for (unsigned i = 0; i < loongvk_capabilities_count; i++) {
      const struct loongvk_capability *cap = &loongvk_capabilities[i];

      if (!cap->name || !cap->implementation || !cap->note)
         notes_ok = false;
      if (cap->state == LOONGVK_CAPABILITY_EXPERIMENTAL && !cap->gate)
         gates_ok = false;
      if (cap->state == LOONGVK_CAPABILITY_UNIMPLEMENTED && cap->gate)
         gates_ok = false;
      for (unsigned j = i + 1; j < loongvk_capabilities_count; j++) {
         if (strcmp(cap->name, loongvk_capabilities[j].name) == 0)
            unique = false;
      }
   }
   CHECK(unique, "a capability name appears twice in the table");
   CHECK(gates_ok,
         "an experimental row needs a gate, an unimplemented row must not have one");
   CHECK(notes_ok, "every row needs an implementation and a note");

   /* C2: unknown names fail closed. */
   clear_env();
   CHECK(!loongvk_capability_enabled("VK_EXT_does_not_exist"),
         "an unknown capability is not advertised");
   CHECK(!loongvk_capability_enabled(NULL),
         "a null capability name is not advertised");

   /* C3: the default set is the implemented one. */
   CHECK(!loongvk_capability_enabled("VK_KHR_vulkan_memory_model"),
         "the memory model has no implementation and defaults to off");
   CHECK(!loongvk_capability_enabled("vulkanMemoryModel"),
         "the memory-model feature defaults to off");
   CHECK(!loongvk_capability_enabled("VK_EXT_graphics_pipeline_library"),
         "the pipeline library is an experiment, not a claim");
   CHECK(loongvk_capability_enabled("VK_KHR_cooperative_matrix"),
         "a measured capability stays advertised by default");
   CHECK(loongvk_capability_is_conformance("VK_KHR_cooperative_matrix"),
         "a default capability counts as conformance");
   CHECK(!loongvk_capability_is_conformance("VK_EXT_graphics_pipeline_library"),
         "a gated row never counts as conformance");

   /* C4: a gate turns exactly its own row on. */
   setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "1", 1);
   CHECK(loongvk_capability_enabled("VK_KHR_vulkan_memory_model"),
         "the switch enables its row");
   CHECK(!loongvk_capability_enabled("VK_EXT_graphics_pipeline_library"),
         "one switch does not enable another row");
   setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "0", 1);
   CHECK(!loongvk_capability_enabled("VK_KHR_vulkan_memory_model"),
         "LOONGVK_x=0 disables like an unset variable");
   clear_env();

   /* C5: conformance mode ignores the gates. */
   setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "1", 1);
   setenv("LOONGVK_CONFORMANCE", "1", 1);
   CHECK(!loongvk_capability_enabled("VK_KHR_vulkan_memory_model"),
         "a conformance run does not advertise a non-conformance row");
   clear_env();

   /* C6: an unimplemented row cannot be turned on at all. */
   setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "1", 1);
   CHECK(!loongvk_capability_enabled(
            "vulkanMemoryModelAvailabilityVisibilityChains"),
         "an unimplemented row stays off even with the switch set");
   clear_env();

   /* C7: what the driver hands to the runtime follows the table. */
   {
      struct vk_device_extension_table extensions;
      struct vk_features features;

      memset(&extensions, 0, sizeof(extensions));
      memset(&features, 0, sizeof(features));
      loongvk_get_device_extensions(&extensions);
      loongvk_get_device_features(&features);
      CHECK(!extensions.KHR_vulkan_memory_model &&
            !extensions.EXT_graphics_pipeline_library &&
            !extensions.EXT_shader_object &&
            !extensions.KHR_shader_fma,
            "the driver advertises a gated extension without its switch");
      CHECK(!features.vulkanMemoryModel &&
            !features.vulkanMemoryModelDeviceScope &&
            !features.vulkanMemoryModelAvailabilityVisibilityChains,
            "the driver advertises a gated feature without its switch");
      CHECK(extensions.KHR_cooperative_matrix,
            "a measured extension stays advertised");

      setenv("LOONGVK_ENABLE_VULKAN_MEMORY_MODEL", "1", 1);
      memset(&extensions, 0, sizeof(extensions));
      memset(&features, 0, sizeof(features));
      loongvk_get_device_extensions(&extensions);
      loongvk_get_device_features(&features);
      CHECK(extensions.KHR_vulkan_memory_model &&
            features.vulkanMemoryModel &&
            features.vulkanMemoryModelDeviceScope,
            "the switch does not reach the driver's tables");

      setenv("LOONGVK_CONFORMANCE", "1", 1);
      memset(&extensions, 0, sizeof(extensions));
      loongvk_get_device_extensions(&extensions);
      CHECK(!extensions.KHR_vulkan_memory_model,
            "conformance mode does not advertise the row either");
      clear_env();
   }

   if (failures)
      fprintf(stderr, "loongvk capability table: %u failure(s)\n", failures);
   return failures;
}
