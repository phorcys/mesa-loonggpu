# Vulkan core command gap

What the ICD actually implements, per Vulkan core version, measured against
Mesa's `src/vulkan/registry/vk.xml` and the driver sources.  The table is
recomputed by `src/loonggpu/vulkan/tests/verify_vulkan_core_gap.py`; that test
fails when this file and the code disagree, so the version claim cannot drift
away from the implementation without the test saying so.

## How the gap is computed

* core commands per version: the union of `VK_BASE_*`, `VK_COMPUTE_*` and
  `VK_GRAPHICS_*` `VK_VERSION_<major>_<minor>` feature commands in `vk.xml`;
* implemented: a `loonggpu_<Cmd>` definition in `src/loonggpu/vulkan/*.c`, or a
  `vk_common_<Cmd>` fallback in `src/vulkan/runtime/*.c` (the runtime generic
  implementations the dispatch table uses when the driver has none);
* the gap is cumulative: a 1.3 claim also promises every 1.0-1.2 command.

## Gap tables

| Version | Missing | Commands |
|---|---|---|
| 1.0 | 0 |  |
| 1.1 | 0 |  |
| 1.2 | 0 |  |
| 1.3 | 0 |  |

## Declared version 1.3

The instance, the physical device and both ICD manifests declare
`apiVersion 1.3.0`. The core command table has entries through 1.3. CTS
exercises the graphics and compute behavior independently of this inventory.

The last command that was missing, `CmdDispatchBase`, is implemented: the ICD
records the base group, the compute submission writes it into the implicit
argument block's `global_offset` fields, and LCO's compute selectors add
those fields to `workgroup_id` (`cs_global_offset_staged`). A compute queue is
exposed when the kernel reports native CPIPE support. The current queue executes
basic SSBO, shared-memory and command-barrier CTS cases. The hardware dispatch
probe also checks Vulkan 1.0 subgroup ballot, vote and lane-read operations.
The nonzero base-group CTS case passes on LG200.

The query pool family is implemented too: occlusion pools allocate one 64-bit
slot per query in a host-mapped BO and the GPIPE begin/end packets write the
covered-sample count there; results read the slot once the serial of the ending
submission retired, so an unfinished query answers VK_NOT_READY instead of a
guessed count.  Pipeline statistics and timestamps stay out: there is no
verified per-stage counter or timestamp source and timestampPeriod remains zero.

## Why this list differs from a grep of `loonggpu_<Cmd>`

A grep for `loonggpu_<Cmd>` names misses the runtime fallbacks.  The dynamic
state commands (`CmdSetCullMode` and friends) are provided by `vk_common_*`, so
they are not missing from the dispatch table; conversely a command the driver
now implements itself (the query-pool family, for example) is invisible to a
grep of the runtime.  Both directions matter, which is why the test derives the
set from the registry plus both implementation sources instead of a hand-kept
list.

The ICD advertises `VK_EXT_extended_dynamic_state` and the base feature of
`VK_EXT_extended_dynamic_state2`. Direct, indexed and
indirect draws capture the active topology, vertex bindings, viewport,
scissor, rasterization and depth/stencil state. Hardware submission and
occlusion queries use the state of each recorded draw, including primitive
restart, depth bias enable and rasterizer discard. The feature table in
`loonggpu_physical_device.c` lists the extensions available on the device.

## Presentation extensions

`VK_KHR_swapchain`, `VK_KHR_display`, `VK_KHR_display_swapchain` and
`VK_EXT_headless_surface` are advertised.  A headless swapchain consumes its
waits in queue order; a display swapchain flips the image's framebuffer with an
atomic plane commit and returns after the switch.  Both acquire and present
compare the CRTC's current mode with the surface extent and return
`VK_ERROR_OUT_OF_DATE_KHR` when they differ, so a hotplug event or another
client's mode change reaches the application instead of producing a stale flip.

`VK_KHR_present_wait` and `VK_KHR_present_id` are **not** advertised.  Exporting
a present id and waiting on it needs a per-present completion timeline; present
here is synchronous and has no such timeline, and a stub returning
`VK_SUCCESS` for a wait that never happened would be a false capability.
`VK_KHR_incremental_present` and the fence-based present extensions are absent
for the same reason.

## Query and timestamp capability

`VK_QUERY_TYPE_OCCLUSION` pools are implemented (create/destroy/reset,
`vkCmdBeginQuery`/`vkCmdEndQuery`, results with wait/availability and
`vkCmdCopyQueryPoolResults` for host-mapped destinations).  `VK_QUERY_TYPE_PIPELINE_STATISTICS`
and `VK_QUERY_TYPE_TIMESTAMP` are refused at pool creation with
`VK_ERROR_FEATURE_NOT_PRESENT`: no verified per-stage counter exists and
`timestampPeriod` is zero, so advertising them would be a false capability.

The sample counter comes from the GPIPE query packets.  The begin packet has to
ride in the draw's own state record: a standalone begin does not restart the
counter, and the probe showed an empty query inheriting the previous total until
the begin was embedded the way the prototype embeds it.  With the embedded form
a full-screen triangle reports 1352 samples, an empty range reports zero, the
copied result matches and a reset query answers VK_NOT_READY.  A range that
spans more than one draw batch keeps counting across them and ends with a
standalone end packet, which reports the accumulated total.
