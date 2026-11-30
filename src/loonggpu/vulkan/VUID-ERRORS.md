# Driver error contracts and VUID inventory

A Vulkan application (and CTS) can only rely on an error the driver documents and
tests.  This file is that inventory for the LoongGPU ICD: every row is a condition
the driver actively rejects at an API boundary, the error it returns, the function
that enforces it, and the host test that pins the behaviour.

The table is machine-checked by `tests/test_loonggpu_vuid_errors.c`
(`meson test loonggpu_vuid_errors_tests`): each row's implementation file must exist
and contain the named function, and each named host test must exist and mention it.
The checker fails if a row is added without code, if an id is duplicated or out of
order, or if a row's VUID column is neither a literal `VUID-` string nor
`UNRESOLVED`.

## What this file is not

- **No fabricated VUID text.** Mesa's `src/vulkan/registry/vk.xml` carries no VUID
  strings (checked: `grep -c VUID src/vulkan/registry/vk.xml` returns 0), so a real
  specification identifier cannot be derived from the tree.  Rows therefore carry
  `UNRESOLVED` in the VUID column with the reason **needs the Vulkan specification
  text and a CTS case**, and the condition/error pair the driver actually
  implements is stated instead.  Only VUIDs already cited by this driver appear
  literally (see "VUIDs cited in code" below).
- **No CTS result.** Nothing here claims a CTS or Vulkan-conformance outcome; it is
  the driver-side contract list that such a run would validate.
- **No internal paths.** Out-of-memory, device-lost and `VK_ERROR_UNKNOWN` paths of
  internal builders are deliberately excluded: they are failure propagation, not
  contracts an application can key on.  Submit-time rejections that *should* have
  been caught at record/create time are marked `deferred` in the condition and are
  tracked debt (see "Known contract debt").

## Row format

```
| id | Vulkan entry point | rejected condition | returned error | implementation | host test | VUID |
```

`implementation` is `file.c:loonggpu_Function`; `host test` is a file under
`src/loonggpu/vulkan/tests/` or `-` when only the code location pins the row today.

## Buffer

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-001 | vkCreateBuffer | `size == 0` | VK_ERROR_INITIALIZATION_FAILED | loonggpu_buffer.c:loonggpu_CreateBuffer | test_loonggpu_async_bind.c | UNRESOLVED |
| VE-002 | vkCreateBuffer | external handle type not OPAQUE_FD/dma-buf | VK_ERROR_INVALID_EXTERNAL_HANDLE | loonggpu_buffer.c:loonggpu_CreateBuffer | test_loonggpu_async_bind.c | UNRESOLVED |
| VE-003 | vkBindBufferMemory | buffer already bound | VK_ERROR_INITIALIZATION_FAILED | loonggpu_buffer.c:loonggpu_BindBufferMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-004 | vkBindBufferMemory | memoryOffset not GPU-page aligned | VK_ERROR_INITIALIZATION_FAILED | loonggpu_buffer.c:loonggpu_BindBufferMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-005 | vkBindBufferMemory | binding exceeds the memory object | VK_ERROR_INITIALIZATION_FAILED | loonggpu_buffer.c:loonggpu_BindBufferMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-006 | vkBindBufferMemory2 | same three checks through the KHR/1.1 path | VK_ERROR_INITIALIZATION_FAILED | loonggpu_buffer.c:loonggpu_BindBufferMemory2 | - | UNRESOLVED |
| VE-007 | vkCreateBufferView | undefined format or missing buffer | VK_ERROR_FORMAT_NOT_SUPPORTED | loonggpu_buffer_view.c:loonggpu_CreateBufferView | test_loonggpu_core_surface.c | UNRESOLVED |

## Image and image view

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-008 | vkCreateImage | tiling is not LINEAR | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-009 | vkCreateImage | imageType is not 2D | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-010 | vkCreateImage | usage outside the supported mask | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-011 | vkCreateImage | mipLevels/arrayLayers/samples beyond one | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-012 | vkCreateImage | extent zero/over 4096 or depth not 1 | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-013 | vkCreateImage | external handle type not OPAQUE_FD/dma-buf | VK_ERROR_INVALID_EXTERNAL_HANDLE | loonggpu_image.c:loonggpu_CreateImage | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-014 | vkBindImageMemory | image already bound | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_BindImageMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-015 | vkBindImageMemory | offset not GPU-page aligned | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_BindImageMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-016 | vkBindImageMemory | binding exceeds the memory object | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_BindImageMemory | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-017 | vkBindImageMemory2 | same checks through the KHR/1.1 path | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_BindImageMemory2 | - | UNRESOLVED |
| VE-018 | vkCreateImageView | image view without an image | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImageView | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-019 | vkCreateImageView | viewType other than 2D, or non-zero flags | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImageView | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-020 | vkCreateImageView | subresource range outside the single 2D subresource | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImageView | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-021 | vkCreateImageView | component remapping requested | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImageView | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-022 | vkCreateImageView | format is neither the image format nor its depth variant | VK_ERROR_INITIALIZATION_FAILED | loonggpu_image.c:loonggpu_CreateImageView | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-023 | vkGetPhysicalDeviceImageFormatProperties2 | external handle supported but format unused for it | VK_ERROR_FORMAT_NOT_SUPPORTED | loonggpu_physical_device.c:loonggpu_GetPhysicalDeviceImageFormatProperties2 | test_loonggpu_memory_fd.c | UNRESOLVED |

## Memory

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-024 | vkAllocateMemory | import/export external handle type unsupported | VK_ERROR_INVALID_EXTERNAL_HANDLE | loonggpu_memory.c:loonggpu_AllocateMemory | test_loonggpu_memory_fd.c | UNRESOLVED |
| VE-025 | vkAllocateMemory | dedicated allocation or unsupported pNext combination | VK_ERROR_INVALID_EXTERNAL_HANDLE | loonggpu_memory.c:loonggpu_AllocateMemory | test_loonggpu_memory_fd.c | UNRESOLVED |
| VE-026 | vkGetMemoryFdPropertiesKHR | handle type is not DMA_BUF | VK_ERROR_INVALID_EXTERNAL_HANDLE | loonggpu_memory.c:loonggpu_GetMemoryFdPropertiesKHR | test_loonggpu_memory_fd.c | UNRESOLVED |
| VE-027 | vkMapMemory | device-local type, already mapped, or range outside the allocation | VK_ERROR_MEMORY_MAP_FAILED | loonggpu_memory.c:loonggpu_MapMemory | test_loonggpu_mapped_memory.c | UNRESOLVED |
| VE-028 | vkMapMemory | cached host-shadow size overflows | VK_ERROR_MEMORY_MAP_FAILED | loonggpu_memory.c:loonggpu_MapMemory | test_loonggpu_mapped_memory.c | UNRESOLVED |

## Descriptors, layouts and pipelines

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-029 | vkCreateDescriptorSetLayout | layout not supported by GetDescriptorSetLayoutSupport (flags, binding flags, slot budget) | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_descriptor.c:loonggpu_CreateDescriptorSetLayout | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-030 | vkCreateDescriptorSetLayout | immutable sampler field unsupported by the packer | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_descriptor.c:loonggpu_CreateDescriptorSetLayout | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-031 | vkCreatePipelineLayout | flags, more than four set layouts, or too many push ranges | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_descriptor.c:loonggpu_CreatePipelineLayout | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-032 | vkCreatePipelineLayout | a set layout handle is NULL | VK_ERROR_INITIALIZATION_FAILED | loonggpu_descriptor.c:loonggpu_CreatePipelineLayout | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-033 | vkCreatePipelineLayout | push constant range size/offset/alignment outside the 128-byte window | VK_ERROR_INITIALIZATION_FAILED | loonggpu_descriptor.c:loonggpu_CreatePipelineLayout | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-034 | vkCreateDescriptorPool | descriptor type outside the pool's capacity table | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_descriptor.c:loonggpu_CreateDescriptorPool | test_loonggpu_binding_errors.c | UNRESOLVED |
| VE-035 | vkAllocateDescriptorSets | pool quota exhausted for a descriptor type | VK_ERROR_OUT_OF_POOL_MEMORY | loonggpu_descriptor.c:loonggpu_AllocateDescriptorSets | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-036 | vkAllocateDescriptorSets | maxSets quota exhausted | VK_ERROR_OUT_OF_POOL_MEMORY | loonggpu_descriptor.c:loonggpu_AllocateDescriptorSets | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-037 | vkCreateShaderModule | codeSize zero or not a multiple of four | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateShaderModule | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-038 | vkCreateComputePipelines | missing pipeline layout | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateComputePipelines | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-039 | vkCreateComputePipelines | compute shader did not compile | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateComputePipelines | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-040 | vkCreateGraphicsPipelines | renderPass is NULL but dynamic rendering is not enabled | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_pipeline.c:loonggpu_CreateGraphicsPipelines | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-041 | vkCreateGraphicsPipelines | renderPass is NULL and no VkPipelineRenderingCreateInfo | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateGraphicsPipelines | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-042 | vkCreateGraphicsPipelines | missing pipeline layout, or a depth/stencil format with no encoding | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateGraphicsPipelines | test_loonggpu_descriptor_state.c | UNRESOLVED |
| VE-043 | vkCreateGraphicsPipelines | color attachment count exceeds the device limit | VK_ERROR_INITIALIZATION_FAILED | loonggpu_pipeline.c:loonggpu_CreateGraphicsPipelines | - | UNRESOLVED |

## Command buffers and recording-time rejections

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-044 | vkBeginCommandBuffer | command buffer already in the recording state | VK_ERROR_INITIALIZATION_FAILED | loonggpu_cmd_buffer.c:loonggpu_BeginCommandBuffer | test_loonggpu_command_storage.c | UNRESOLVED |
| VE-045 | vkBeginCommandBuffer | secondary buffer without pInheritanceInfo | VK_ERROR_INITIALIZATION_FAILED | loonggpu_cmd_buffer.c:loonggpu_BeginCommandBuffer | test_loonggpu_command_storage.c | UNRESOLVED |
| VE-046 | vkEndCommandBuffer | command buffer not recording | VK_ERROR_INITIALIZATION_FAILED | loonggpu_cmd_buffer.c:loonggpu_EndCommandBuffer | test_loonggpu_command_storage.c | UNRESOLVED |
| VE-047 | vkCmdBindVertexBuffers2 | binding range exceeds the vertex binding table | VK_ERROR_UNKNOWN | loonggpu_cmd_buffer.c:loonggpu_CmdBindVertexBuffers2 | test_loonggpu_core_surface.c | UNRESOLVED |
| VE-048 | vkCmdWriteTimestamp2 | missing pool, invalid query index or non-timestamp pool | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_query.c:loonggpu_CmdWriteTimestamp2 | test_loonggpu_core_surface.c | UNRESOLVED |

## Synchronisation, queries, WSI and display

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-049 | vkCreateEvent | flags other than VK_EVENT_CREATE_DEVICE_ONLY_BIT | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_event.c:loonggpu_CreateEvent | test_loonggpu_command_sync.c | UNRESOLVED |
| VE-050 | vkCreateQueryPool | query type other than occlusion | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_query.c:loonggpu_CreateQueryPool | - | UNRESOLVED |
| VE-051 | vkCmdResetQueryPool | pool outside the admitted occlusion form | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_query.c:loonggpu_CmdResetQueryPool | - | UNRESOLVED |
| VE-052 | vkCmdCopyQueryPoolResults | destination not host mapped | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_device.c:loonggpu_queue_commands | - | UNRESOLVED |
| VE-053 | vkCmdBeginQuery / vkCmdEndQuery | pool outside the admitted occlusion form | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_query.c:loonggpu_CmdBeginQuery | - | UNRESOLVED |
| VE-054 | vkCreateSwapchainKHR | format/colour space/usage/transform/alpha/present mode or extent outside the surface contract | VK_ERROR_INITIALIZATION_FAILED | loonggpu_wsi.c:loonggpu_CreateSwapchainKHR | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-055 | vkCreateSwapchainKHR | swapchain format has no descriptor encoding | VK_ERROR_INITIALIZATION_FAILED | loonggpu_wsi.c:loonggpu_CreateSwapchainKHR | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-056 | vkCreateSwapchainKHR | display swapchain extent differs from the surface mode | VK_ERROR_INITIALIZATION_FAILED | loonggpu_wsi.c:loonggpu_CreateSwapchainKHR | test_loonggpu_image_runtime.c | UNRESOLVED |
| VE-057 | vkCreateDisplayModeKHR | no connector mode matches the requested extent/refresh | VK_ERROR_INITIALIZATION_FAILED | loonggpu_display.c:loonggpu_CreateDisplayModeKHR | - | UNRESOLVED |
| VE-058 | vkGetDisplayPlaneCapabilitiesKHR | plane cannot scan the display | VK_ERROR_INITIALIZATION_FAILED | loonggpu_display.c:loonggpu_GetDisplayPlaneCapabilitiesKHR | - | UNRESOLVED |
| VE-059 | vkCreateDisplayPlaneSurfaceKHR | surface needs an enumerated display, identity transform and opaque alpha; unknown plane | VK_ERROR_INITIALIZATION_FAILED | loonggpu_display.c:loonggpu_CreateDisplayPlaneSurfaceKHR | - | UNRESOLVED |

## Deferred validation: errors returned by vkQueueSubmit

These are contracts an application can observe, but they surface at submit time
instead of at the call that introduced the invalid state.  They are listed so the
debt is visible, not because the shape is final.

| id | entry point | rejected condition | error | implementation | test | VUID |
|---|---|---|---|---|---|---|
| VE-060 | vkQueueSubmit | submit carries a bind (timeline wait-before-signal) or is protected | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_device.c:loonggpu_queue_submit | test_loonggpu_submit_errors.c | UNRESOLVED |
| VE-061 | vkQueueSubmit | a wait or signal is not a DRM syncobj-backed vk_sync | VK_ERROR_FEATURE_NOT_PRESENT | loonggpu_device.c:loonggpu_queue_submit | test_loonggpu_submit_errors.c | UNRESOLVED |
| VE-062 | vkQueueSubmit | a recorded descriptor state cannot be packed | VK_ERROR_INITIALIZATION_FAILED | loonggpu_device.c:loonggpu_queue_submit | test_loonggpu_submit_errors.c | UNRESOLVED |
| VE-063 | vkQueueSubmit | a recorded draw has no render scope or missing state | VK_ERROR_INITIALIZATION_FAILED | loonggpu_device.c:loonggpu_queue_submit | test_loonggpu_submit_errors.c | UNRESOLVED |

## VUIDs cited in code

`VUID-VkCopyDescriptorSet-srcSet-00349` (overlapping source/destination ranges in
one set) is cited by `loonggpu_descriptor.c` in `loonggpu_UpdateDescriptorSets`.
That usage is application-invalid, so the driver skips the copy instead of
returning an error; it is listed here because the identifier is in-tree and the
checker requires every literal `VUID-` in this file to also appear in the sources.

## Known contract debt

1. **Submit-time validation (VE-066..VE-069).** Descriptor/draw-state and sync-type
   rejections belong at record or create time.  Moving them needs a recording-time
   validity model; until then the errors stay as documented.
2. **VUID text.** Every row is `UNRESOLVED` on the specification side.  Closing it
   needs the Vulkan specification checked out next to the tree plus a CTS run; the
   driver's condition/error pair is what this file pins today.
3. **Rows without a host test.** `-` in the test column means only the code
   location pins the row.  Adding the case is cheap for the render-pass,
   query-pool and display rows; it is deliberately not claimed here.
