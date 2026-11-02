/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * The capability table.
 *
 * Each row records an extension or feature that needs a reason: its state, the
 * environment gate that enables it, the implementation that backs it, and why
 * the state is what it is.  The extension and feature tables in
 * loongvk_physical_device.c ask loongvk_capability_enabled() instead of writing
 * a literal, so "is it advertised?" and "why?" have a single answer.
 *
 * A row that is not in the table is advertised unconditionally and documented
 * by the comment above it in loongvk_physical_device.c.
 */

#include "loonggpu/vulkan/loongvk_capabilities.h"

#include <stdlib.h>
#include <string.h>

const struct loongvk_capability loongvk_capabilities[] = {
   {
      .name = "VK_EXT_graphics_pipeline_library",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_GRAPHICS_PIPELINE_LIBRARY",
      .implementation = "loongvk_physical_device.c: extensions, "
                        "loongvk_GetPhysicalDeviceFeatures2 (graphicsPipelineLibrary)",
      .note = "The pipeline path only consumes "
              "VkGraphicsPipelineLibraryCreateInfoEXT through Mesa's runtime; no "
              "CTS row set for it passes, so the row stays behind the gate and "
              "never counts as conformance.",
   },
   {
      .name = "VK_EXT_shader_object",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_SHADER_OBJECT",
      .implementation = "loongvk_shader.c: loongvk_device_shader_ops, plus the "
                        "common Create/Destroy/GetShaderBinaryData/BindShaders",
      .note = "The shader-object vtable and the common "
              "Create/Destroy/GetShaderBinaryData/BindShaders path exist; the "
              "rows that exercise them do not pass yet, so the row stays behind "
              "the gate.",
   },
   {
      .name = "VK_KHR_cooperative_matrix",
      .state = LOONGVK_CAPABILITY_IMPLEMENTED,
      .gate = NULL,
      .implementation = "loongvk_physical_device.c: properties; LCO v_mma_8816 "
                        "carrier (lco_select_nir_*), vtn_cmat.c stride scaling",
      .note = "The scalar int8 and the multicomponent forms are covered by the "
              "cooperative-matrix CTS rows and by the driver's own matrix tests.",
   },
   {
      .name = "VK_KHR_shader_fma",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_SHADER_FMA",
      .implementation = "LCO native f32/f64 FMA carriers",
      .note = "The f32 and f64 carriers implement the exact fused multiply-add; "
              "f16 inputs are widened to f32 first, so the contract does not "
              "hold for them and the row stays behind the gate.",
   },
   {
      .name = "VK_KHR_vulkan_memory_model",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_VULKAN_MEMORY_MODEL",
      .implementation = "none: no VulkanMemoryModel or MakeAvailable/MakeVisible "
                        "lowering exists in the LCO compile paths, only "
                        "execution-domain waits in lco_select_barrier()",
      .note = "No VulkanMemoryModel or MakeAvailable/MakeVisible lowering "
              "exists: the compile paths implement execution-domain waits only, "
              "and the compute memory-model rows fail on their results.  The row "
              "is gated rather than advertised, because an advertisement a "
              "consumer relies on is a feature claim.",
   },
   {
      .name = "graphicsPipelineLibrary",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_GRAPHICS_PIPELINE_LIBRARY",
      .implementation = "loongvk_physical_device.c: "
                        "loongvk_GetPhysicalDeviceFeatures2",
      .note = "Reported exactly when the extension is advertised, so a query "
              "cannot promise a feature whose extension is missing.",
   },
   {
      .name = "vulkanMemoryModel",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_VULKAN_MEMORY_MODEL",
      .implementation = "none, same as VK_KHR_vulkan_memory_model",
      .note = "Follows the extension: a feature cannot be advertised for an "
              "extension that is not.",
   },
   {
      .name = "vulkanMemoryModelAvailabilityVisibilityChains",
      .state = LOONGVK_CAPABILITY_UNIMPLEMENTED,
      .gate = NULL,
      .implementation = "none",
      .note = "No availability/visibility chain lowering exists, so the row is "
              "never advertised and no environment switch can turn it on.",
   },
   {
      .name = "vulkanMemoryModelDeviceScope",
      .state = LOONGVK_CAPABILITY_EXPERIMENTAL,
      .gate = "LOONGVK_ENABLE_VULKAN_MEMORY_MODEL",
      .implementation = "graphics fragment path only: ordered LG200 check for "
                        "Device-scope Acquire/Release in lco_select_barrier()",
      .note = "Only the graphics path orders device-scope acquire and release; "
              "the compute path has no equivalent, so the feature follows the "
              "extension's gate.",
   },
};

const unsigned loongvk_capabilities_count =
   sizeof(loongvk_capabilities) / sizeof(loongvk_capabilities[0]);

const struct loongvk_capability *
loongvk_capability_find(const char *name)
{
   if (!name)
      return NULL;

   for (unsigned i = 0; i < loongvk_capabilities_count; i++) {
      if (strcmp(loongvk_capabilities[i].name, name) == 0)
         return &loongvk_capabilities[i];
   }
   return NULL;
}

static bool
loongvk_env_enabled(const char *name)
{
   const char *value = getenv(name);

   /* LOONGVK_x=0 disables as surely as an unset variable, so a wrapper that
    * exports every switch does not have to unset them again. */
   return value && value[0] != '\0' && strcmp(value, "0") != 0;
}

bool
loongvk_capability_conformance_mode(void)
{
   return loongvk_env_enabled("LOONGVK_CONFORMANCE");
}

bool
loongvk_capability_enabled(const char *name)
{
   const struct loongvk_capability *capability = loongvk_capability_find(name);

   /* Fail closed: a name nobody wrote down is not advertised. */
   if (!capability)
      return false;

   switch (capability->state) {
   case LOONGVK_CAPABILITY_IMPLEMENTED:
      return capability->gate ? loongvk_env_enabled(capability->gate) : true;

   case LOONGVK_CAPABILITY_EXPERIMENTAL:
      if (!capability->gate)
         return false;
      /* A conformance run reports the implemented set only. */
      if (loongvk_capability_conformance_mode())
         return false;
      return loongvk_env_enabled(capability->gate);

   case LOONGVK_CAPABILITY_UNIMPLEMENTED:
      return false;
   }

   return false;
}

bool
loongvk_capability_is_conformance(const char *name)
{
   const struct loongvk_capability *capability = loongvk_capability_find(name);

   if (!capability)
      return false;

   return capability->state == LOONGVK_CAPABILITY_IMPLEMENTED &&
          capability->gate == NULL;
}
