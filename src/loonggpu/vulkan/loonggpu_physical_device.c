/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <drm_fourcc.h>

#include "loonggpu_private.h"

#include "loonggpu_entrypoints.h"

#include "loonggpu_cs_limits.h"
#include "loonggpu_etc.h"
#include "loonggpu_format.h"

#include "vk_alloc.h"
#include "vk_format.h"
#include "vk_physical_device_features.h"
#include "vk_util.h"
#include "util/u_math.h"
#include "util/u_sync_provider.h"

const struct vk_device_extension_table loonggpu_device_extensions = {
   .KHR_swapchain = true,
   .KHR_device_group = true,
   .KHR_display_swapchain = true,
   .EXT_multi_draw = true,
   .EXT_conditional_rendering = true,
   .EXT_provoking_vertex = true,
   .EXT_depth_bias_control = true,
   .EXT_depth_range_unrestricted = true,
   .EXT_transform_feedback = true,
   .EXT_primitives_generated_query = true,
   .EXT_depth_clamp_control = true,
   .EXT_depth_clamp_zero_one = true,
   .KHR_depth_clamp_zero_one = true,
   .EXT_depth_clip_control = true,
   .EXT_depth_clip_enable = true,
   .EXT_color_write_enable = true,
   .EXT_vertex_attribute_divisor = true,
   .KHR_vertex_attribute_divisor = true,
   .EXT_extended_dynamic_state = true,
   .EXT_extended_dynamic_state2 = true,
   .EXT_extended_dynamic_state3 = true,
   .EXT_descriptor_indexing = true,
   .EXT_texel_buffer_alignment = true,
   .KHR_dynamic_rendering = true,
   .KHR_synchronization2 = true,
   .KHR_copy_commands2 = true,
   .KHR_compute_shader_derivatives = true,
   .NV_compute_shader_derivatives = true,
   .KHR_zero_initialize_workgroup_memory = true,
   .KHR_shader_atomic_int64 = true,
   .KHR_bind_memory2 = true,
   .EXT_memory_budget = true,
   .EXT_memory_priority = true,
   .EXT_device_memory_report = true,
   .KHR_map_memory2 = true,
   .EXT_map_memory_placed = true,
   .KHR_buffer_device_address = true,
   .KHR_get_memory_requirements2 = true,
   .KHR_dedicated_allocation = true,
   .KHR_image_format_list = true,
   .KHR_vulkan_memory_model = true,
   .KHR_format_feature_flags2 = true,
   .KHR_draw_indirect_count = true,
   .EXT_index_type_uint8 = true,
   .KHR_index_type_uint8 = true,
   .EXT_primitive_topology_list_restart = true,
   .EXT_primitive_restart_index = true,
   .KHR_create_renderpass2 = true,
   /* LG200 draws directly to the attachment. A NONE load skips the clear,
    * and ending a render pass requires no attachment store. */
   .KHR_load_store_op_none = true,
   .EXT_load_store_op_none = true,
   .KHR_depth_stencil_resolve = true,
   .KHR_imageless_framebuffer = true,
   .KHR_push_descriptor = true,
   .KHR_descriptor_update_template = true,
   .KHR_shader_draw_parameters = true,
   .KHR_shader_float16_int8 = true,
   .KHR_shader_float_controls = true,
   .KHR_spirv_1_4 = true,
   .KHR_shader_integer_dot_product = true,
   .KHR_shader_non_semantic_info = true,
   .KHR_workgroup_memory_explicit_layout = true,
   .KHR_shader_subgroup_extended_types = true,
   .KHR_cooperative_matrix = true,
   .KHR_shader_subgroup_uniform_control_flow = true,
   .KHR_shader_terminate_invocation = true,
   .KHR_shader_expect_assume = true,
   .EXT_shader_replicated_composites = true,
   .KHR_storage_buffer_storage_class = true,
   .KHR_8bit_storage = true,
   .KHR_16bit_storage = true,
   .KHR_sampler_ycbcr_conversion = true,
   .EXT_4444_formats = true,
   .EXT_ycbcr_2plane_444_formats = true,
   .KHR_variable_pointers = true,
   .KHR_multiview = true,
   .KHR_maintenance1 = true,
   .KHR_maintenance2 = true,
   .KHR_maintenance3 = true,
   .KHR_maintenance4 = true,
   .KHR_maintenance7 = true,
   .KHR_sampler_mirror_clamp_to_edge = true,
   .EXT_sampler_filter_minmax = true,
   .EXT_non_seamless_cube_map = true,
   .KHR_timeline_semaphore = true,
   .KHR_relaxed_block_layout = true,
   .KHR_uniform_buffer_standard_layout = true,
   .KHR_separate_depth_stencil_layouts = true,
   .KHR_external_semaphore = true,
   .KHR_external_semaphore_fd = true,
   .KHR_external_memory = true,
   .KHR_external_memory_fd = true,
   .EXT_external_memory_dma_buf = true,
   .KHR_external_fence = true,
   .KHR_external_fence_fd = true,
   .EXT_host_query_reset = true,
   .EXT_image_robustness = true,
   .EXT_image_2d_view_of_3d = true,
   .EXT_image_drm_format_modifier = true,
   .EXT_image_sliced_view_of_3d = true,
   .EXT_texture_compression_astc_hdr = true,
   .EXT_inline_uniform_block = true,
   .EXT_attachment_feedback_loop_layout = true,
   .EXT_attachment_feedback_loop_dynamic_state = true,
   .EXT_nested_command_buffer = true,
   .EXT_scalar_block_layout = true,
   .EXT_separate_stencil_usage = true,
   .EXT_subgroup_size_control = true,
   .EXT_pipeline_creation_cache_control = true,
   .EXT_pipeline_creation_feedback = true,
   .EXT_private_data = true,
   .EXT_tooling_info = true,
   .EXT_physical_device_drm = true,
   .EXT_shader_demote_to_helper_invocation = true,
   .EXT_shader_subgroup_ballot = true,
   .EXT_shader_subgroup_vote = true,
   .EXT_shader_viewport_index_layer = true,
};

#define LOONGGPU_SUBGROUP_OPERATIONS \
   (VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | \
    VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | \
    VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT | \
    VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_CLUSTERED_BIT)

static VkShaderStageFlags
loonggpu_subgroup_stages(const struct loonggpu_physical_device *pdev)
{
   VkShaderStageFlags stages = VK_SHADER_STAGE_FRAGMENT_BIT;
   if (pdev->info.features & DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE)
      stages |= VK_SHADER_STAGE_COMPUTE_BIT;
   return stages;
}

static VkPhysicalDeviceSubgroupSizeControlProperties
loonggpu_subgroup_size_properties(const struct loonggpu_physical_device *pdev)
{
   return (VkPhysicalDeviceSubgroupSizeControlProperties) {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
      .minSubgroupSize = LCO_ABI_WAVE_SIZE,
      .maxSubgroupSize = LCO_ABI_WAVE_SIZE,
      .maxComputeWorkgroupSubgroups =
         pdev->vk.properties.maxComputeWorkGroupInvocations / LCO_ABI_WAVE_SIZE,
      .requiredSubgroupSizeStages = loonggpu_subgroup_stages(pdev),
   };
}

static VkResult
loonggpu_physical_device_from_fd(struct loonggpu_instance *instance,
                                 int fd,
                                 drmDevicePtr drm_device,
                                 struct vk_physical_device **pdev_out);

VkResult
loonggpu_create_drm_physical_device(struct vk_instance *vk_instance,
                                    drmDevicePtr drm_device,
                                    struct vk_physical_device **pdev_out)
{
   struct loonggpu_instance *instance =
      container_of(vk_instance, struct loonggpu_instance, vk);

   if (!(drm_device->available_nodes & (1 << DRM_NODE_RENDER)))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   const char *path = drm_device->nodes[DRM_NODE_RENDER];
   int fd = open(path, O_RDWR | O_CLOEXEC);
   if (fd < 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   VkResult result = VK_ERROR_INCOMPATIBLE_DRIVER;
   drmVersionPtr version = drmGetVersion(fd);
   if (!version)
      goto fail_fd;

   bool compatible = strcmp(version->name, "loonggpu") == 0;
   drmFreeVersion(version);
   if (!compatible)
      goto fail_fd;

   result = loonggpu_physical_device_from_fd(instance, fd, drm_device, pdev_out);
   if (result == VK_SUCCESS)
      return result;

fail_fd:
   close(fd);
   return result;
}

static VkResult
loonggpu_physical_device_from_fd(struct loonggpu_instance *instance,
                                 int fd,
                                 drmDevicePtr drm_device,
                                 struct vk_physical_device **pdev_out)
{
   VkResult result;
   struct loonggpu_drm_info drm_info;
   int ret = loonggpu_drm_query(fd, &drm_info);
   if (ret)
      return vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                       "failed to query the render node: %s", strerror(-ret));
   if (drm_device->bustype != DRM_BUS_PCI || !drm_device->businfo.pci)
      return VK_ERROR_INCOMPATIBLE_DRIVER;
   const drmPciBusInfo *pci = drm_device->businfo.pci;
   drm_info.pci_location = ((uint64_t)pci->domain << 16) | (pci->bus << 8) |
                           (pci->dev << 3) | pci->func;
   const struct loonggpu_drm_info *info = &drm_info;
   const uint32_t max_invocations = info->features & DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE
      ? LOONGGPU_MAX_LOGICAL_INVOCATIONS
      : loonggpu_compute_max_invocations(info->features);
   const bool timestamps = info->features & DRM_LOONGGPU_FEATURE_GPU_TIMESTAMP;
   if (!loonggpu_winsys_supports_device(info))
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct loonggpu_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      return result;
   }

   pdev->render_fd = fd;
   pdev->info = drm_info;
   pdev->sparse = loonggpu_sparse_backend_select(fd, info);
   pdev->display_fd = -1;

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &loonggpu_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);
   struct vk_properties properties = {
      .apiVersion = loonggpu_api_version(),
      .driverVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
      .vendorID = 0x0014,
      .deviceID = 0x7a35,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
      .minMemoryMapAlignment = info->gpu_page_size ? info->gpu_page_size : 4096,
      .bufferImageGranularity = info->gpu_page_size,
      .sparseAddressSpaceSize = pdev->sparse ? pdev->sparse->budget : 0,
      .maxStorageBufferRange = 1u << 30,
      .maxUniformBufferRange = 65536,
      .minUniformBufferOffsetAlignment = 16,
      .minStorageBufferOffsetAlignment = 16,
      .integerDotProduct8BitUnsignedAccelerated = true,
      .integerDotProduct8BitSignedAccelerated = true,
      .integerDotProduct8BitMixedSignednessAccelerated = true,
      .integerDotProduct4x8BitPackedUnsignedAccelerated = true,
      .integerDotProduct4x8BitPackedSignedAccelerated = true,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = true,
      /* v_dp4a accelerates the packed dot product, but does not saturate the
       * accumulator. Integer clmp is inert on this instruction, so the
       * saturating-accumulation properties must remain false. */
      .integerDotProductAccumulatingSaturating8BitUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated = false,
      .integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated = false,
      .maxSamplerAllocationCount = 4096,
      .maxImageArrayLayers = LOONGGPU_MAX_COLOR_ARRAY_LAYERS,
      .maxBoundDescriptorSets = 4,
      .maxTexelBufferElements = LOONGGPU_MAX_TEXEL_BUFFER_ELEMENTS,
      .minTexelBufferOffsetAlignment = LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT,
      /* Native indexed draws support effective indices through INT32_MAX. */
      .maxDrawIndexedIndexValue = INT32_MAX,
      /* Honest for this driver: a command buffer records at most this many
       * draws, so CmdDrawIndirectCount cannot issue more than that from one
       * call.  The specification requires the limit to be at least 1. */
      .maxDrawIndirectCount = UINT32_MAX,
      .maxSamplerLodBias = LOONGGPU_MAX_SAMPLER_LOD_BIAS,
      .maxSamplerAnisotropy = 16.0f,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = 8,
      .maxPerStageDescriptorInputAttachments = 4,
      .maxDescriptorSetInputAttachments = 4,
      .maxDescriptorSetUniformBuffersDynamic = 8,
      .maxDescriptorSetStorageBuffersDynamic = 8,
      .maxSampleMaskWords = 1,
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.4375f,
      .subPixelInterpolationOffsetBits = 4,
      .framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT,
      .viewportBoundsRange = { -8192.0f, 8191.0f },
      .viewportSubPixelBits = 0,
      .pointSizeRange = { 1.0f, LOONGGPU_MAX_POINT_SIZE },
      .lineWidthRange = { 1.0f, LOONGGPU_MAX_LINE_WIDTH },
      .pointSizeGranularity = 0.125f,
      .lineWidthGranularity = 0.5f,
      .strictLines = VK_FALSE,
      .standardSampleLocations = VK_FALSE,
      .optimalBufferCopyOffsetAlignment = info->gpu_page_size,
      .optimalBufferCopyRowPitchAlignment = info->gpu_page_size,
      .nonCoherentAtomSize = LOONGGPU_NON_COHERENT_ATOM_SIZE,
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 4,
      .maxClipDistances = 8,
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      .discreteQueuePriorities = 2,
      .timestampComputeAndGraphics = timestamps,
      .timestampPeriod = timestamps ? 4.0f / 3.0f : 0.0f,
      .maxMemoryAllocationCount = 4096,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .maxPerStageResources = 128,
      .maxPerStageDescriptorStorageBuffers = 64,
      .maxComputeWorkGroupInvocations = max_invocations,
      .maxComputeWorkGroupCount = { 65535, 65535, 65535 },
      .maxComputeWorkGroupSize = { max_invocations, max_invocations,
                                   LOONGGPU_MAX_COMPUTE_WORKGROUP_Z },
      /* Limits the implementation actually relies on.  Leaving them zero made
       * the validation layer reject every push-constant block, colour
       * attachment and viewport the driver documents. */
      .maxPushConstantsSize = LOONGGPU_MAX_PUSH_CONSTANTS,
      .maxColorAttachments = LOONGGPU_MAX_COLOR_ATTACHMENTS,
      .maxViewports = 1,
      .maxViewportDimensions = { 4096, 4096 },
      .maxImageDimension1D = 4096,
      .maxImageDimension2D = 4096,
      .maxImageDimension3D = LOONGGPU_MAX_IMAGE_DIMENSION_3D,
      .maxImageDimensionCube = 4096,
      .maxFramebufferWidth = 4096,
      .maxFramebufferHeight = 4096,
      .maxFramebufferLayers = LOONGGPU_MAX_COLOR_ARRAY_LAYERS,
      .maxMultiDrawCount = 1024,
      .maxTransformFeedbackStreams = 1,
      .maxTransformFeedbackBuffers = 4,
      .maxTransformFeedbackBufferSize = LOONGGPU_MAX_BUFFER_SIZE,
      .maxTransformFeedbackStreamDataSize = 512,
      .maxTransformFeedbackBufferDataSize = 512,
      .maxTransformFeedbackBufferDataStride = 512,
      .transformFeedbackQueries = true,
      .transformFeedbackDraw = true,
      .provokingVertexModePerPipeline = true,
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,
      .maxVertexInputAttributes = 32,
      .maxVertexInputBindings = LOONGGPU_VERTEX_BINDINGS,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 128, /* Position and 31 varying quads. */
      /* Keep one varying slot available for the interpolated clip W. */
      .maxFragmentInputComponents = 124,
      .maxFragmentOutputAttachments = 4,
      .maxComputeSharedMemorySize = LOONGGPU_MAX_COMPUTE_SHARED_MEMORY,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 16,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 4,
      /* The 1024-slot table accommodates these totals in a single set. */
      .maxDescriptorSetSamplers = 96,
      .maxDescriptorSetUniformBuffers = 72,
      .maxDescriptorSetSampledImages = 96,
      .maxDescriptorSetStorageBuffers = 64,
      .maxDescriptorSetStorageImages = 24,
      .maxStorageBufferRange = 1u << 30,
   };
   struct stat node;
   if (fstat(fd, &node) == 0 && S_ISCHR(node.st_mode)) {
      properties.drmHasRender = true;
      properties.drmRenderMajor = major(node.st_rdev);
      properties.drmRenderMinor = minor(node.st_rdev);
   }
   if ((drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) &&
       stat(drm_device->nodes[DRM_NODE_PRIMARY], &node) == 0 &&
       S_ISCHR(node.st_mode)) {
      properties.drmHasPrimary = true;
      properties.drmPrimaryMajor = major(node.st_rdev);
      properties.drmPrimaryMinor = minor(node.st_rdev);
   }
   snprintf(properties.deviceName, sizeof(properties.deviceName),
            "LoongGPU LG200 (%u CU)", info->num_cu);

   /* Logical queues share the device VM and engine queues.  The frontend
    * currently supports two logical queue workers; the kernel queue limit
    * alone does not describe that frontend capacity. */
   pdev->queue_family = (VkQueueFamilyProperties) {
      .queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT |
                    (pdev->sparse ? VK_QUEUE_SPARSE_BINDING_BIT : 0),
      .queueCount = MIN2(2u, info->max_queues ? info->max_queues : 1),
      .timestampValidBits = timestamps ? 64 : 0,
      .minImageTransferGranularity = { 1, 1, 1 },
   };

   if (info->features & DRM_LOONGGPU_FEATURE_COMPUTE_QUEUE)
      pdev->queue_family.queueFlags |= VK_QUEUE_COMPUTE_BIT;

   /* Stable identities: a zero UUID is no identity at all, and applications
    * persist pipeline caches under the pipeline-cache UUID.  All three are
    * hashes of stable device facts plus the build, so they stay the same across
    * processes and change with the device or the build. */
   loonggpu_winsys_uuid(properties.pipelineCacheUUID,
                        "loonggpu-pipeline-cache", info);
   loonggpu_winsys_uuid(properties.deviceUUID, "loonggpu-device", info);
   loonggpu_winsys_uuid(properties.driverUUID, "loonggpu-driver", info);

   struct vk_device_extension_table extensions = loonggpu_device_extensions;
   /* Experimental application compatibility. These capability declarations
    * allow DXVK adapter creation while the full feature coverage is pending. */
   const char *dxvk = getenv("LOONGGPU_DXVK_COMPAT");
   const bool dxvk_compat = dxvk && strcmp(dxvk, "1") == 0;
   extensions.EXT_robustness2 = dxvk_compat;
   extensions.KHR_robustness2 = dxvk_compat;
   extensions.KHR_maintenance5 = dxvk_compat;
   extensions.KHR_maintenance6 = dxvk_compat;
   if (dxvk_compat) {
      properties.maxDrawIndexedIndexValue = UINT32_MAX;
      properties.maxViewports = 16;
   }
   properties.minPlacedMemoryMapAlignment = sysconf(_SC_PAGESIZE);
   extensions.KHR_calibrated_timestamps = timestamps;
   extensions.EXT_calibrated_timestamps = timestamps;
   extensions.KHR_global_priority = info->features & DRM_LOONGGPU_FEATURE_QUEUE_PRIORITY;
   extensions.EXT_global_priority = extensions.KHR_global_priority;
   extensions.EXT_global_priority_query = extensions.KHR_global_priority;
   extensions.KHR_shader_atomic_int64 =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
   extensions.KHR_zero_initialize_workgroup_memory =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
   extensions.KHR_shader_subgroup_uniform_control_flow =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;

   extensions.KHR_cooperative_matrix =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
   extensions.KHR_compute_shader_derivatives =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
   extensions.NV_compute_shader_derivatives = extensions.KHR_compute_shader_derivatives;
   extensions.KHR_workgroup_memory_explicit_layout =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;

   struct vk_features features = { 0 };
   features.sparseBinding = pdev->sparse != NULL;
   features.sparseResidencyBuffer = pdev->sparse != NULL;
   features.sparseResidencyImage2D = pdev->sparse != NULL;
   features.sparseResidencyImage3D = pdev->sparse != NULL;
   features.sparseResidency4Samples = pdev->sparse && (pdev->sparse->samples & VK_SAMPLE_COUNT_4_BIT);
   features.sparseResidencyAliased = pdev->sparse != NULL;
   features.memoryMapPlaced = true;
   features.memoryUnmapReserve = true;
   features.fullDrawIndexUint32 = dxvk_compat;
   features.multiViewport = dxvk_compat;
   features.robustBufferAccess2 = dxvk_compat;
   features.nullDescriptor = dxvk_compat;
   features.maintenance5 = dxvk_compat;
   features.maintenance6 = dxvk_compat;
   features.globalPriorityQuery = extensions.KHR_global_priority;
   features.deviceMemoryReport = true;
   features.memoryPriority = true;
   features.samplerAnisotropy = true;
   features.variableMultisampleRate = true;
   features.shaderStorageImageMultisample = true;
   features.shaderResourceResidency = pdev->sparse != NULL;
   features.shaderResourceMinLod = true;
   features.shaderStorageImageReadWithoutFormat = true;
   features.shaderStorageImageWriteWithoutFormat = true;
   features.textureCompressionETC2 = true;
   features.textureCompressionASTC_HDR = true;
   features.textureCompressionASTC_LDR = true;
   features.textureCompressionBC = true;
   /* LG200 geometry runs through the shared dynamic SIO1 path.  Its
    * invocation field is five bits, so 32 is the architectural limit. */
   features.transformFeedback = true;
   features.primitivesGeneratedQuery = true;
   features.primitivesGeneratedQueryWithRasterizerDiscard = true;
   features.depthBounds = true;
   features.geometryShader = true;
   features.shaderTessellationAndGeometryPointSize = true;
   properties.maxGeometryShaderInvocations = 32;
   properties.maxGeometryInputComponents = 64;
   properties.maxGeometryOutputComponents = 128;
   properties.maxGeometryOutputVertices = 256;
   properties.maxGeometryTotalOutputComponents = 1024;
   features.shaderOutputLayer = true;
   features.shaderOutputViewportIndex = true;
   features.descriptorIndexing = true;
   features.runtimeDescriptorArray = true;
   features.shaderUniformBufferArrayNonUniformIndexing = true;
   features.shaderSampledImageArrayNonUniformIndexing = true;
   features.shaderInputAttachmentArrayNonUniformIndexing = true;
   features.shaderStorageImageArrayNonUniformIndexing = true;
   features.shaderStorageBufferArrayNonUniformIndexing = true;
   features.shaderInputAttachmentArrayDynamicIndexing = true;
   features.shaderUniformTexelBufferArrayDynamicIndexing = true;
   features.shaderUniformTexelBufferArrayNonUniformIndexing = true;
   features.shaderStorageTexelBufferArrayDynamicIndexing = true;
   features.shaderStorageTexelBufferArrayNonUniformIndexing = true;
   features.descriptorBindingUniformBufferUpdateAfterBind = true;
   features.descriptorBindingSampledImageUpdateAfterBind = true;
   features.descriptorBindingStorageImageUpdateAfterBind = true;
   features.descriptorBindingStorageBufferUpdateAfterBind = true;
   features.descriptorBindingUniformTexelBufferUpdateAfterBind = true;
   features.descriptorBindingStorageTexelBufferUpdateAfterBind = true;
   features.descriptorBindingUpdateUnusedWhilePending = true;
   features.descriptorBindingPartiallyBound = true;
   features.descriptorBindingVariableDescriptorCount = true;
   features.shaderFloat16 = extensions.KHR_shader_float16_int8;
   features.shaderInt8 = extensions.KHR_shader_float16_int8;
   features.shaderInt16 = true;
   features.shaderInt64 = true;
   features.shaderBufferInt64Atomics = extensions.KHR_shader_atomic_int64;
   features.shaderSharedInt64Atomics = extensions.KHR_shader_atomic_int64;
   features.shaderFloat64 = true;
   features.shaderDrawParameters = true;
   features.storageBuffer8BitAccess = true;
   features.uniformAndStorageBuffer8BitAccess = true;
   features.storagePushConstant8 = true;
   features.storageBuffer16BitAccess = true;
   features.uniformAndStorageBuffer16BitAccess = true;
   features.storagePushConstant16 = true;
   features.storageInputOutput16 = true;
   features.variablePointersStorageBuffer = true;
   features.variablePointers = true;
   features.multiview = true;
   features.multiviewGeometryShader = features.geometryShader;
   features.formatA4R4G4B4 = extensions.EXT_4444_formats;
   features.formatA4B4G4R4 = extensions.EXT_4444_formats;
   features.ycbcr2plane444Formats = extensions.EXT_ycbcr_2plane_444_formats;
   features.samplerFilterMinmax = true;
   features.nonSeamlessCubeMap = true;
   features.samplerMirrorClampToEdge = extensions.KHR_sampler_mirror_clamp_to_edge;
   features.drawIndirectCount = extensions.KHR_draw_indirect_count;
   features.bufferDeviceAddress = extensions.KHR_buffer_device_address;
   features.bufferDeviceAddressCaptureReplay = features.bufferDeviceAddress;
   features.vertexAttributeInstanceRateDivisor = true;
   features.vertexAttributeInstanceRateZeroDivisor = true;
   features.multiDraw = true;
   features.conditionalRendering = true;
   features.inheritedConditionalRendering = true;
   features.depthBiasControl = extensions.EXT_depth_bias_control;
   /* The format-dependent unit is exact. D16 uses a scaled Z24 carrier
    * and D32 uses the maximum depth exponent of the primitive. */
   features.depthBiasExact = features.depthBiasControl;
   features.floatRepresentation = features.depthBiasControl;
   features.leastRepresentableValueForceUnormRepresentation = features.depthBiasControl;
   features.depthClampControl = extensions.EXT_depth_clamp_control;
   features.depthClampZeroOne = extensions.KHR_depth_clamp_zero_one;
   features.depthClipEnable = extensions.EXT_depth_clip_enable;
   features.extendedDynamicState3DepthClipEnable =
      extensions.EXT_extended_dynamic_state3 && features.depthClipEnable;
   features.depthClipControl = extensions.EXT_depth_clip_control;
   features.provokingVertexLast = true;
   features.colorWriteEnable = extensions.EXT_color_write_enable;
   features.extendedDynamicState = extensions.EXT_extended_dynamic_state;
   features.extendedDynamicState2 = extensions.EXT_extended_dynamic_state2;
   features.extendedDynamicState2LogicOp = extensions.EXT_extended_dynamic_state2;
   features.extendedDynamicState3AlphaToCoverageEnable = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3DepthClampEnable = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3RasterizationSamples = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3SampleMask = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3AlphaToOneEnable = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3ColorBlendEquation = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3ColorBlendEnable = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3LogicOpEnable = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3ColorWriteMask = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3PolygonMode = extensions.EXT_extended_dynamic_state3;
   features.extendedDynamicState3DepthClipNegativeOneToOne =
      extensions.EXT_extended_dynamic_state3 && features.depthClipControl;
   features.extendedDynamicState3ProvokingVertexMode = extensions.EXT_extended_dynamic_state3;
   features.texelBufferAlignment = extensions.EXT_texel_buffer_alignment;
   features.dynamicRendering = extensions.KHR_dynamic_rendering;
   features.hostQueryReset = extensions.EXT_host_query_reset;
   features.pipelineCreationCacheControl = true;
   features.privateData = extensions.EXT_private_data;
   features.maintenance4 = extensions.KHR_maintenance4;
   features.maintenance7 = extensions.KHR_maintenance7;
   features.shaderIntegerDotProduct = extensions.KHR_shader_integer_dot_product;
   features.primitiveRestartIndex = extensions.EXT_primitive_restart_index;
   features.primitiveTopologyListRestart = extensions.EXT_primitive_topology_list_restart;
   features.indexTypeUint8 = extensions.EXT_index_type_uint8;
   features.shaderTerminateInvocation = extensions.KHR_shader_terminate_invocation;
   /* SPIR-V translation copies OpExpectKHR's value and ignores the hints. */
   features.shaderExpectAssume = extensions.KHR_shader_expect_assume;
   features.shaderReplicatedComposites = extensions.EXT_shader_replicated_composites;
   features.shaderDemoteToHelperInvocation = extensions.EXT_shader_demote_to_helper_invocation;
   features.shaderZeroInitializeWorkgroupMemory =
      extensions.KHR_zero_initialize_workgroup_memory;
   features.computeDerivativeGroupQuads = extensions.KHR_compute_shader_derivatives;
   features.computeDerivativeGroupLinear = extensions.KHR_compute_shader_derivatives;
   features.cooperativeMatrix = extensions.KHR_cooperative_matrix;
   features.workgroupMemoryExplicitLayout = extensions.KHR_workgroup_memory_explicit_layout;
   features.workgroupMemoryExplicitLayoutScalarBlockLayout = extensions.KHR_workgroup_memory_explicit_layout;
   features.workgroupMemoryExplicitLayout8BitAccess = extensions.KHR_workgroup_memory_explicit_layout;
   features.workgroupMemoryExplicitLayout16BitAccess = extensions.KHR_workgroup_memory_explicit_layout;
   /* Timeline publication uses the DRM timeline/CPU-wait provider. */
   features.timelineSemaphore = true;
   features.uniformBufferStandardLayout = true;
   features.scalarBlockLayout = true;
   features.imagelessFramebuffer = true;
   features.separateDepthStencilLayouts = true;
   features.shaderSubgroupExtendedTypes = true;
   features.shaderSubgroupUniformControlFlow = extensions.KHR_shader_subgroup_uniform_control_flow;
   features.subgroupBroadcastDynamicId = true;
   /* The only selectable subgroup size is the native wave. Legal full
    * subgroup workgroups already have a multiple of this width in X. */
   features.subgroupSizeControl = true;
   features.vulkanMemoryModel = true;
   features.vulkanMemoryModelDeviceScope = true;
   features.vulkanMemoryModelAvailabilityVisibilityChains = true;
   features.robustImageAccess = true;
   features.attachmentFeedbackLoopLayout = true;
   /* Both forms of feedback use the regular attachment and texture paths
    * on LG200. The common command entry point records the aspect mask. */
   features.attachmentFeedbackLoopDynamicState = extensions.EXT_attachment_feedback_loop_dynamic_state;
   features.nestedCommandBuffer = extensions.EXT_nested_command_buffer;
   features.nestedCommandBufferRendering = features.nestedCommandBuffer;
   features.nestedCommandBufferSimultaneousUse = features.nestedCommandBuffer;
   features.image2DViewOf3D = true;
   features.sampler2DViewOf3D = true;
   features.imageSlicedViewOf3D = true;
   features.inlineUniformBlock = true;
   features.descriptorBindingInlineUniformBlockUpdateAfterBind = true;
   features.computeFullSubgroups =
      (pdev->queue_family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
   features.synchronization2 = extensions.KHR_synchronization2;

   result = vk_physical_device_init(&pdev->vk, &instance->vk,
                                    &extensions, &features,
                                    &properties, &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail_pdev;

   struct util_sync_provider *provider = util_sync_provider_drm(pdev->render_fd);
   if (!provider) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
   } else {
      result = loonggpu_init_sync_types(pdev, provider);
      provider->finalize(provider);
   }
   if (result != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      goto fail_pdev;
   }

   result = loonggpu_wsi_init(pdev);
   if (result != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      goto fail_pdev;
   }

   *pdev_out = &pdev->vk;

   return VK_SUCCESS;

fail_pdev:
   vk_free(&instance->vk.alloc, pdev);
   return result;
}

void
loonggpu_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct loonggpu_physical_device *pdev =
      container_of(vk_pdev, struct loonggpu_physical_device, vk);
   struct loonggpu_instance *instance =
      container_of(vk_pdev->instance, struct loonggpu_instance, vk);

   for (uint32_t i = 0; i < pdev->display_count; i++) {
      struct loonggpu_display *display = pdev->displays[i];

      for (uint32_t m = 0; m < display->mode_count; m++) {
         vk_object_base_finish(&display->modes[m]->base);
         vk_free(&instance->vk.alloc, display->modes[m]);
      }
      vk_free(&instance->vk.alloc, display->modes);
      vk_object_base_finish(&display->base);
      vk_free(&instance->vk.alloc, display);
   }
   vk_free(&instance->vk.alloc, pdev->displays);
   if (pdev->display_fd_owned)
      close(pdev->display_fd);
   wsi_device_finish(&pdev->wsi, &instance->vk.alloc);
   close(pdev->render_fd);
   vk_physical_device_finish(&pdev->vk);
   vk_free(&instance->vk.alloc, pdev);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, props) {
      props->queueFamilyProperties = pdev->queue_family;

      vk_foreach_struct(ext, props->pNext) {
         switch (ext->sType) {
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES_KHR: {
            VkQueueFamilyGlobalPriorityPropertiesKHR *p = (void *)ext;
            static const VkQueueGlobalPriorityKHR priorities[] = {
               VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR,
               VK_QUEUE_GLOBAL_PRIORITY_MEDIUM_KHR,
               VK_QUEUE_GLOBAL_PRIORITY_HIGH_KHR,
            };
            memset(p->priorities, 0, sizeof(p->priorities));
            p->priorityCount = 0;
            if (pdev->vk.supported_extensions.KHR_global_priority) {
               p->priorityCount = ARRAY_SIZE(priorities);
               memcpy(p->priorities, priorities, sizeof(priorities));
            }
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_VIDEO_PROPERTIES_KHR: {
            VkQueueFamilyVideoPropertiesKHR *p =
               (VkQueueFamilyVideoPropertiesKHR *)ext;
            p->sType = ext->sType;
            p->pNext = ext->pNext;
            p->videoCodecOperations = 0;
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_QUERY_RESULT_STATUS_PROPERTIES_KHR: {
            VkQueueFamilyQueryResultStatusPropertiesKHR *p =
               (VkQueueFamilyQueryResultStatusPropertiesKHR *)ext;
            p->sType = ext->sType;
            p->pNext = ext->pNext;
            p->queryResultStatusSupport = VK_FALSE;
            break;
         }
         case VK_STRUCTURE_TYPE_QUEUE_FAMILY_CHECKPOINT_PROPERTIES_2_NV: {
            VkQueueFamilyCheckpointProperties2NV *p =
               (VkQueueFamilyCheckpointProperties2NV *)ext;
            p->sType = ext->sType;
            p->pNext = ext->pNext;
            p->checkpointExecutionStageMask = 0;
            break;
         }
         default:
            break;
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   const struct loonggpu_drm_info *info = &pdev->info;
   VkPhysicalDeviceMemoryProperties *mp = &pMemoryProperties->memoryProperties;

   memset(mp, 0, sizeof(*mp));

   mp->memoryHeapCount = LOONGGPU_HEAP_COUNT;
   mp->memoryHeaps[LOONGGPU_HEAP_VRAM].size = info->vram_size;
   mp->memoryHeaps[LOONGGPU_HEAP_VRAM].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
   mp->memoryHeaps[LOONGGPU_HEAP_GTT].size = info->gtt_size;
   mp->memoryHeaps[LOONGGPU_HEAP_GTT].flags = 0;

   mp->memoryTypeCount = LOONGGPU_MEMORY_TYPE_COUNT;
   mp->memoryTypes[0].heapIndex = LOONGGPU_HEAP_VRAM;
   mp->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   mp->memoryTypes[1].heapIndex = LOONGGPU_HEAP_GTT;
   mp->memoryTypes[1].propertyFlags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
   mp->memoryTypes[LOONGGPU_MEMORY_CACHED].heapIndex = LOONGGPU_HEAP_GTT;
   mp->memoryTypes[LOONGGPU_MEMORY_CACHED].propertyFlags =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

   vk_foreach_struct(ext, pMemoryProperties->pNext) {
      if (ext->sType ==
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *p =
            (VkPhysicalDeviceMemoryBudgetPropertiesEXT *)ext;

         memset(p->heapBudget, 0, sizeof(p->heapBudget));
         memset(p->heapUsage, 0, sizeof(p->heapUsage));
         loonggpu_winsys_memory_usage(pdev->render_fd, p->heapUsage);
         for (uint32_t i = 0; i < mp->memoryHeapCount; i++) {
            const uint64_t size = mp->memoryHeaps[i].size;
            uint64_t used;
            const uint64_t param = i == LOONGGPU_HEAP_VRAM ?
               DRM_LOONGGPU_PARAM_VRAM_USAGE : DRM_LOONGGPU_PARAM_GTT_USAGE;
            /* Older kernels only report capacity. On newer kernels subtract
             * allocations outside this process, including kernel resources. */
            uint64_t other = 0;
            if (!loonggpu_drm_query_param(pdev->render_fd, param, &used))
               other = used - MIN2(used, p->heapUsage[i]);
            p->heapBudget[i] = size - MIN2(other, size - 1);
         }
      }
   }
}


/*
 * The queries the validation layer (and applications) make before creating
 * anything.  They were missing, so a layered instance dereferenced a null
 * driver entry; the values come from the properties/features/limits the driver
 * already advertises.
 */
#define LOONGGPU_UPDATE_AFTER_BIND_LIMITS(limits) \
   .maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX, \
   .robustBufferAccessUpdateAfterBind = VK_TRUE, \
   .maxPerStageDescriptorUpdateAfterBindSamplers = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxPerStageDescriptorUpdateAfterBindUniformBuffers = (limits)->maxPerStageDescriptorUniformBuffers, \
   .maxPerStageDescriptorUpdateAfterBindStorageBuffers = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxPerStageDescriptorUpdateAfterBindSampledImages = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxPerStageDescriptorUpdateAfterBindStorageImages = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxPerStageDescriptorUpdateAfterBindInputAttachments = (limits)->maxPerStageDescriptorInputAttachments, \
   .maxDescriptorSetUpdateAfterBindSamplers = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxDescriptorSetUpdateAfterBindUniformBuffers = (limits)->maxDescriptorSetUniformBuffers, \
   .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = (limits)->maxDescriptorSetUniformBuffersDynamic, \
   .maxDescriptorSetUpdateAfterBindStorageBuffers = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = (limits)->maxDescriptorSetStorageBuffersDynamic, \
   .maxDescriptorSetUpdateAfterBindSampledImages = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxDescriptorSetUpdateAfterBindStorageImages = LOONGGPU_UPDATE_AFTER_BIND_SLOTS, \
   .maxDescriptorSetUpdateAfterBindInputAttachments = (limits)->maxDescriptorSetInputAttachments, \
   .maxPerStageUpdateAfterBindResources = LOONGGPU_UPDATE_AFTER_BIND_SLOTS

#define LOONGGPU_DEPTH_STENCIL_RESOLVE_PROPERTIES                            \
   .supportedStencilResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |         \
                                   VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT, \
   .supportedDepthResolveModes = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |           \
                                 VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT | \
                                 VK_RESOLVE_MODE_AVERAGE_BIT,                \
   .independentResolve = VK_TRUE, .independentResolveNone = VK_TRUE

#define LOONGGPU_FLOAT_CONTROLS \
   .denormBehaviorIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL, \
   .shaderSignedZeroInfNanPreserveFloat16 = VK_TRUE, \
   .shaderSignedZeroInfNanPreserveFloat32 = VK_TRUE, \
   .shaderSignedZeroInfNanPreserveFloat64 = VK_TRUE, \
   .shaderDenormPreserveFloat16 = VK_TRUE, \
   .shaderDenormPreserveFloat32 = VK_TRUE, \
   .shaderDenormPreserveFloat64 = VK_TRUE, \
   .shaderDenormFlushToZeroFloat16 = VK_TRUE, \
   .shaderDenormFlushToZeroFloat32 = VK_TRUE, \
   .shaderDenormFlushToZeroFloat64 = VK_TRUE, \
   .shaderRoundingModeRTEFloat16 = VK_TRUE, \
   .shaderRoundingModeRTEFloat32 = VK_TRUE, \
   .shaderRoundingModeRTEFloat64 = VK_TRUE, \
   .shaderRoundingModeRTZFloat16 = VK_TRUE, \
   .shaderRoundingModeRTZFloat32 = VK_TRUE, \
   .shaderRoundingModeRTZFloat64 = VK_TRUE, \
   .roundingModeIndependence = VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_ALL

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                      VkPhysicalDeviceProperties2 *pProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   const struct vk_properties *in = &pdev->vk.properties;
   VkPhysicalDeviceProperties *out = &pProperties->properties;

   memset(out, 0, sizeof(*out));
   out->apiVersion = in->apiVersion;
   out->driverVersion = in->driverVersion;
   out->vendorID = in->vendorID;
   out->deviceID = in->deviceID;
   out->deviceType = in->deviceType;
   memcpy(out->deviceName, in->deviceName, sizeof(out->deviceName));
   memcpy(out->pipelineCacheUUID, in->pipelineCacheUUID,
          sizeof(out->pipelineCacheUUID));

   out->limits.maxImageDimension1D = in->maxImageDimension1D;
   out->limits.maxImageDimension2D = in->maxImageDimension2D;
   out->limits.maxImageDimension3D = in->maxImageDimension3D;
   out->limits.maxImageDimensionCube = in->maxImageDimensionCube;
   out->limits.maxImageArrayLayers = in->maxImageArrayLayers;
   out->limits.maxTexelBufferElements = in->maxTexelBufferElements;
   out->limits.maxUniformBufferRange = in->maxUniformBufferRange;
   out->limits.maxStorageBufferRange = in->maxStorageBufferRange;
   out->limits.maxPushConstantsSize = in->maxPushConstantsSize;
   out->limits.maxMemoryAllocationCount = in->maxMemoryAllocationCount;
   out->limits.maxSamplerAllocationCount = in->maxSamplerAllocationCount;
   out->limits.bufferImageGranularity = in->bufferImageGranularity;
   out->limits.sparseAddressSpaceSize = in->sparseAddressSpaceSize;
   if (pdev->sparse)
      out->sparseProperties = pdev->sparse->properties;
   out->limits.maxBoundDescriptorSets = in->maxBoundDescriptorSets;
   out->limits.maxPerStageDescriptorSamplers = in->maxPerStageDescriptorSamplers;
   out->limits.maxPerStageDescriptorUniformBuffers = in->maxPerStageDescriptorUniformBuffers;
   out->limits.maxPerStageDescriptorStorageBuffers = in->maxPerStageDescriptorStorageBuffers;
   out->limits.maxPerStageDescriptorSampledImages = in->maxPerStageDescriptorSampledImages;
   out->limits.maxPerStageDescriptorStorageImages = in->maxPerStageDescriptorStorageImages;
   out->limits.maxPerStageDescriptorInputAttachments = in->maxPerStageDescriptorInputAttachments;
   out->limits.maxPerStageResources = in->maxPerStageResources;
   out->limits.maxDescriptorSetSamplers = in->maxDescriptorSetSamplers;
   out->limits.maxDescriptorSetUniformBuffers = in->maxDescriptorSetUniformBuffers;
   out->limits.maxDescriptorSetUniformBuffersDynamic = in->maxDescriptorSetUniformBuffersDynamic;
   out->limits.maxDescriptorSetStorageBuffers = in->maxDescriptorSetStorageBuffers;
   out->limits.maxDescriptorSetStorageBuffersDynamic = in->maxDescriptorSetStorageBuffersDynamic;
   out->limits.maxDescriptorSetSampledImages = in->maxDescriptorSetSampledImages;
   out->limits.maxDescriptorSetStorageImages = in->maxDescriptorSetStorageImages;
   out->limits.maxDescriptorSetInputAttachments = in->maxDescriptorSetInputAttachments;
   out->limits.maxVertexInputAttributes = in->maxVertexInputAttributes;
   out->limits.maxVertexInputBindings = in->maxVertexInputBindings;
   out->limits.maxVertexInputAttributeOffset = in->maxVertexInputAttributeOffset;
   out->limits.maxVertexInputBindingStride = in->maxVertexInputBindingStride;
   out->limits.maxVertexOutputComponents = in->maxVertexOutputComponents;
   out->limits.maxTessellationGenerationLevel = in->maxTessellationGenerationLevel;
   out->limits.maxTessellationPatchSize = in->maxTessellationPatchSize;
   out->limits.maxTessellationControlPerVertexInputComponents = in->maxTessellationControlPerVertexInputComponents;
   out->limits.maxTessellationControlPerVertexOutputComponents = in->maxTessellationControlPerVertexOutputComponents;
   out->limits.maxTessellationControlPerPatchOutputComponents = in->maxTessellationControlPerPatchOutputComponents;
   out->limits.maxTessellationControlTotalOutputComponents = in->maxTessellationControlTotalOutputComponents;
   out->limits.maxTessellationEvaluationInputComponents = in->maxTessellationEvaluationInputComponents;
   out->limits.maxTessellationEvaluationOutputComponents = in->maxTessellationEvaluationOutputComponents;
   out->limits.maxGeometryShaderInvocations = in->maxGeometryShaderInvocations;
   out->limits.maxGeometryInputComponents = in->maxGeometryInputComponents;
   out->limits.maxGeometryOutputComponents = in->maxGeometryOutputComponents;
   out->limits.maxGeometryOutputVertices = in->maxGeometryOutputVertices;
   out->limits.maxGeometryTotalOutputComponents = in->maxGeometryTotalOutputComponents;
   out->limits.maxFragmentInputComponents = in->maxFragmentInputComponents;
   out->limits.maxFragmentOutputAttachments = in->maxFragmentOutputAttachments;
   out->limits.maxFragmentDualSrcAttachments = in->maxFragmentDualSrcAttachments;
   out->limits.maxFragmentCombinedOutputResources = in->maxFragmentCombinedOutputResources;
   out->limits.maxComputeSharedMemorySize = in->maxComputeSharedMemorySize;
   out->limits.maxComputeWorkGroupCount[0] = in->maxComputeWorkGroupCount[0];
   out->limits.maxComputeWorkGroupCount[1] = in->maxComputeWorkGroupCount[1];
   out->limits.maxComputeWorkGroupCount[2] = in->maxComputeWorkGroupCount[2];
   out->limits.maxComputeWorkGroupInvocations = in->maxComputeWorkGroupInvocations;
   out->limits.maxComputeWorkGroupSize[0] = in->maxComputeWorkGroupSize[0];
   out->limits.maxComputeWorkGroupSize[1] = in->maxComputeWorkGroupSize[1];
   out->limits.maxComputeWorkGroupSize[2] = in->maxComputeWorkGroupSize[2];
   out->limits.subPixelPrecisionBits = in->subPixelPrecisionBits;
   out->limits.subTexelPrecisionBits = in->subTexelPrecisionBits;
   out->limits.mipmapPrecisionBits = in->mipmapPrecisionBits;
   out->limits.maxDrawIndexedIndexValue = in->maxDrawIndexedIndexValue;
   out->limits.maxDrawIndirectCount = in->maxDrawIndirectCount;
   out->limits.maxSamplerLodBias = in->maxSamplerLodBias;
   out->limits.maxSamplerAnisotropy = in->maxSamplerAnisotropy;
   out->limits.maxViewports = in->maxViewports;
   out->limits.maxViewportDimensions[0] = in->maxViewportDimensions[0];
   out->limits.maxViewportDimensions[1] = in->maxViewportDimensions[1];
   out->limits.viewportBoundsRange[0] = in->viewportBoundsRange[0];
   out->limits.viewportBoundsRange[1] = in->viewportBoundsRange[1];
   out->limits.viewportSubPixelBits = in->viewportSubPixelBits;
   out->limits.minMemoryMapAlignment = in->minMemoryMapAlignment;
   out->limits.minTexelBufferOffsetAlignment = in->minTexelBufferOffsetAlignment;
   out->limits.minUniformBufferOffsetAlignment = in->minUniformBufferOffsetAlignment;
   out->limits.minStorageBufferOffsetAlignment = in->minStorageBufferOffsetAlignment;
   out->limits.minTexelOffset = in->minTexelOffset;
   out->limits.maxTexelOffset = in->maxTexelOffset;
   out->limits.minTexelGatherOffset = in->minTexelGatherOffset;
   out->limits.maxTexelGatherOffset = in->maxTexelGatherOffset;
   out->limits.minInterpolationOffset = in->minInterpolationOffset;
   out->limits.maxInterpolationOffset = in->maxInterpolationOffset;
   out->limits.subPixelInterpolationOffsetBits = in->subPixelInterpolationOffsetBits;
   out->limits.maxFramebufferWidth = in->maxFramebufferWidth;
   out->limits.maxFramebufferHeight = in->maxFramebufferHeight;
   out->limits.maxFramebufferLayers = in->maxFramebufferLayers;
   out->limits.framebufferColorSampleCounts = in->framebufferColorSampleCounts;
   out->limits.framebufferDepthSampleCounts = in->framebufferDepthSampleCounts;
   out->limits.framebufferStencilSampleCounts = in->framebufferStencilSampleCounts;
   out->limits.framebufferNoAttachmentsSampleCounts = in->framebufferNoAttachmentsSampleCounts;
   out->limits.maxColorAttachments = in->maxColorAttachments;
   out->limits.sampledImageColorSampleCounts = in->sampledImageColorSampleCounts;
   out->limits.sampledImageIntegerSampleCounts = in->sampledImageIntegerSampleCounts;
   out->limits.sampledImageDepthSampleCounts = in->sampledImageDepthSampleCounts;
   out->limits.sampledImageStencilSampleCounts = in->sampledImageStencilSampleCounts;
   out->limits.storageImageSampleCounts = in->storageImageSampleCounts;
   out->limits.maxSampleMaskWords = in->maxSampleMaskWords;
   out->limits.timestampComputeAndGraphics = in->timestampComputeAndGraphics;
   out->limits.timestampPeriod = in->timestampPeriod;
   out->limits.maxClipDistances = in->maxClipDistances;
   out->limits.maxCullDistances = in->maxCullDistances;
   out->limits.maxCombinedClipAndCullDistances = in->maxCombinedClipAndCullDistances;
   out->limits.discreteQueuePriorities = in->discreteQueuePriorities;
   out->limits.pointSizeRange[0] = in->pointSizeRange[0];
   out->limits.pointSizeRange[1] = in->pointSizeRange[1];
   out->limits.lineWidthRange[0] = in->lineWidthRange[0];
   out->limits.lineWidthRange[1] = in->lineWidthRange[1];
   out->limits.pointSizeGranularity = in->pointSizeGranularity;
   out->limits.lineWidthGranularity = in->lineWidthGranularity;
   out->limits.strictLines = in->strictLines;
   out->limits.standardSampleLocations = in->standardSampleLocations;
   out->limits.optimalBufferCopyOffsetAlignment = in->optimalBufferCopyOffsetAlignment;
   out->limits.optimalBufferCopyRowPitchAlignment = in->optimalBufferCopyRowPitchAlignment;
   out->limits.nonCoherentAtomSize = in->nonCoherentAtomSize;

   vk_foreach_struct(ext, pProperties->pNext) {
      VkStructureType sType = ext->sType;
      void *pNext = ext->pNext;

      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_PROPERTIES_KHR: {
         VkPhysicalDeviceMaintenance7PropertiesKHR *p = (void *)ext;
         *p = (VkPhysicalDeviceMaintenance7PropertiesKHR) {
            .sType = sType,
            .pNext = pNext,
            .maxDescriptorSetTotalUniformBuffersDynamic = in->maxDescriptorSetUniformBuffersDynamic,
            .maxDescriptorSetTotalStorageBuffersDynamic = in->maxDescriptorSetStorageBuffersDynamic,
            .maxDescriptorSetTotalBuffersDynamic = LOONGGPU_DYNAMIC_DESCRIPTORS,
            .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = in->maxDescriptorSetUniformBuffersDynamic,
            .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = in->maxDescriptorSetStorageBuffersDynamic,
            .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = LOONGGPU_DYNAMIC_DESCRIPTORS,
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LAYERED_API_PROPERTIES_LIST_KHR:
         ((VkPhysicalDeviceLayeredApiPropertiesListKHR *)ext)->layeredApiCount = 0;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_PROPERTIES_EXT: {
         VkPhysicalDeviceNestedCommandBufferPropertiesEXT *p = (void *)ext;
         p->maxCommandBufferNestingLevel = LOONGGPU_MAX_COMMAND_BUFFER_NESTING_LEVEL;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT: {
         VkPhysicalDeviceDrmPropertiesEXT *p = (void *)ext;
         p->hasPrimary = in->drmHasPrimary;
         p->hasRender = in->drmHasRender;
         p->primaryMajor = in->drmPrimaryMajor;
         p->primaryMinor = in->drmPrimaryMinor;
         p->renderMajor = in->drmRenderMajor;
         p->renderMinor = in->drmRenderMinor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT:
         ((VkPhysicalDeviceExtendedDynamicState3PropertiesEXT *)ext)->dynamicPrimitiveTopologyUnrestricted = VK_FALSE;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR:
         ((VkPhysicalDevicePushDescriptorPropertiesKHR *)ext)->maxPushDescriptors = LOONGGPU_MAX_PUSH_DESCRIPTORS;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES: {
         VkPhysicalDeviceVulkan11Properties *p =
            (VkPhysicalDeviceVulkan11Properties *)ext;

         memset(p, 0, sizeof(*p));
         memcpy(p->deviceUUID, in->deviceUUID, sizeof(p->deviceUUID));
         memcpy(p->driverUUID, in->driverUUID, sizeof(p->driverUUID));
         p->sType = sType;
         p->pNext = pNext;
         p->deviceNodeMask = 0;
         p->deviceLUIDValid = VK_FALSE;
         p->subgroupSize = LCO_ABI_WAVE_SIZE;
         p->subgroupSupportedStages = loonggpu_subgroup_stages(pdev);
         p->subgroupSupportedOperations = LOONGGPU_SUBGROUP_OPERATIONS;
         p->subgroupQuadOperationsInAllStages = VK_FALSE;
         p->pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
         p->maxMultiviewViewCount = LOONGGPU_MAX_MULTIVIEW_VIEWS;
         p->maxMultiviewInstanceIndex = UINT32_MAX;
         p->protectedNoFault = VK_FALSE;
         p->maxPerSetDescriptors = LOONGGPU_DESCRIPTOR_SLOTS;
         p->maxMemoryAllocationSize = 1ull << 30;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES: {
         VkPhysicalDeviceVulkan12Properties *p =
            (VkPhysicalDeviceVulkan12Properties *)ext;

         *p = (VkPhysicalDeviceVulkan12Properties){
            .sType = sType, .pNext = pNext, LOONGGPU_UPDATE_AFTER_BIND_LIMITS(in),
            LOONGGPU_FLOAT_CONTROLS, LOONGGPU_DEPTH_STENCIL_RESOLVE_PROPERTIES,
         };
         p->driverID = (VkDriverId)0; /* UNRESOLVED: upstream ID pending */
         snprintf(p->driverName, sizeof(p->driverName), "loonggpu");
         snprintf(p->driverInfo, sizeof(p->driverInfo),
                  "LoongGPU LG200 Vulkan driver (upstream ID pending)");
         /* No Vulkan CTS version has been qualified yet. */
         p->conformanceVersion = (VkConformanceVersion){0};
         p->maxTimelineSemaphoreValueDifference = in->maxTimelineSemaphoreValueDifference;
         p->filterMinmaxSingleComponentFormats = VK_TRUE;
         p->filterMinmaxImageComponentMapping = VK_TRUE;
         p->framebufferIntegerColorSampleCounts = in->framebufferIntegerColorSampleCounts;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: {
         VkPhysicalDeviceTimelineSemaphoreProperties *p =
            (VkPhysicalDeviceTimelineSemaphoreProperties *)ext;
         p->maxTimelineSemaphoreValueDifference = in->maxTimelineSemaphoreValueDifference;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES: {
         VkPhysicalDeviceVulkan13Properties *p =
            (VkPhysicalDeviceVulkan13Properties *)ext;
         const VkPhysicalDeviceSubgroupSizeControlProperties subgroup =
            loonggpu_subgroup_size_properties(pdev);

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->integerDotProduct8BitUnsignedAccelerated = in->integerDotProduct8BitUnsignedAccelerated;
         p->integerDotProduct8BitSignedAccelerated = in->integerDotProduct8BitSignedAccelerated;
         p->integerDotProduct8BitMixedSignednessAccelerated = in->integerDotProduct8BitMixedSignednessAccelerated;
         p->integerDotProduct4x8BitPackedUnsignedAccelerated = in->integerDotProduct4x8BitPackedUnsignedAccelerated;
         p->integerDotProduct4x8BitPackedSignedAccelerated = in->integerDotProduct4x8BitPackedSignedAccelerated;
         p->integerDotProduct4x8BitPackedMixedSignednessAccelerated = in->integerDotProduct4x8BitPackedMixedSignednessAccelerated;
         p->integerDotProductAccumulatingSaturating8BitUnsignedAccelerated =
            in->integerDotProductAccumulatingSaturating8BitUnsignedAccelerated;
         p->integerDotProductAccumulatingSaturating8BitSignedAccelerated =
            in->integerDotProductAccumulatingSaturating8BitSignedAccelerated;
         p->integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
            in->integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated;
         p->minSubgroupSize = subgroup.minSubgroupSize;
         p->maxSubgroupSize = subgroup.maxSubgroupSize;
         p->maxComputeWorkgroupSubgroups = subgroup.maxComputeWorkgroupSubgroups;
         p->requiredSubgroupSizeStages = subgroup.requiredSubgroupSizeStages;
         p->maxBufferSize = LOONGGPU_MAX_BUFFER_SIZE;
         p->maxInlineUniformBlockSize = LOONGGPU_MAX_INLINE_BLOCK_SIZE;
         p->maxPerStageDescriptorInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxDescriptorSetInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxInlineUniformTotalSize = LOONGGPU_MAX_INLINE_BLOCK_SIZE * LOONGGPU_MAX_INLINE_BLOCKS;
         p->storageTexelBufferOffsetAlignmentBytes = LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT;
         p->uniformTexelBufferOffsetAlignmentBytes = LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT;
         p->storageTexelBufferOffsetSingleTexelAlignment = true;
         p->uniformTexelBufferOffsetSingleTexelAlignment = true;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: {
         VkPhysicalDeviceDriverProperties *p =
            (VkPhysicalDeviceDriverProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         /* 0 is not a registered VkDriverId; the upstream registration is an
          * open item, so no other driver's ID is borrowed. */
         p->driverID = (VkDriverId)0;
         snprintf(p->driverName, sizeof(p->driverName), "loonggpu");
         snprintf(p->driverInfo, sizeof(p->driverInfo),
                  "LoongGPU LG200 Vulkan driver (upstream ID pending)");
         /* No Vulkan CTS version has been qualified yet. */
         p->conformanceVersion = (VkConformanceVersion){0};
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES: {
         VkPhysicalDeviceDepthStencilResolveProperties *p =
            (VkPhysicalDeviceDepthStencilResolveProperties *)ext;

         *p = (VkPhysicalDeviceDepthStencilResolveProperties){
            .sType = sType, .pNext = pNext, LOONGGPU_DEPTH_STENCIL_RESOLVE_PROPERTIES,
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: {
         VkPhysicalDeviceFloatControlsProperties *p =
            (VkPhysicalDeviceFloatControlsProperties *)ext;

         *p = (VkPhysicalDeviceFloatControlsProperties){
            .sType = sType, .pNext = pNext, LOONGGPU_FLOAT_CONTROLS,
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: {
         VkPhysicalDeviceDescriptorIndexingProperties *p =
            (VkPhysicalDeviceDescriptorIndexingProperties *)ext;

         *p = (VkPhysicalDeviceDescriptorIndexingProperties){
            .sType = sType, .pNext = pNext, LOONGGPU_UPDATE_AFTER_BIND_LIMITS(in),
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_FILTER_MINMAX_PROPERTIES: {
         VkPhysicalDeviceSamplerFilterMinmaxProperties *p =
            (VkPhysicalDeviceSamplerFilterMinmaxProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->filterMinmaxSingleComponentFormats = VK_TRUE;
         p->filterMinmaxImageComponentMapping = VK_TRUE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES: {
         VkPhysicalDeviceShaderIntegerDotProductProperties *p =
            (VkPhysicalDeviceShaderIntegerDotProductProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->integerDotProduct8BitUnsignedAccelerated = in->integerDotProduct8BitUnsignedAccelerated;
         p->integerDotProduct8BitSignedAccelerated = in->integerDotProduct8BitSignedAccelerated;
         p->integerDotProduct8BitMixedSignednessAccelerated = in->integerDotProduct8BitMixedSignednessAccelerated;
         p->integerDotProduct4x8BitPackedUnsignedAccelerated = in->integerDotProduct4x8BitPackedUnsignedAccelerated;
         p->integerDotProduct4x8BitPackedSignedAccelerated = in->integerDotProduct4x8BitPackedSignedAccelerated;
         p->integerDotProduct4x8BitPackedMixedSignednessAccelerated = in->integerDotProduct4x8BitPackedMixedSignednessAccelerated;
         p->integerDotProductAccumulatingSaturating8BitUnsignedAccelerated =
            in->integerDotProductAccumulatingSaturating8BitUnsignedAccelerated;
         p->integerDotProductAccumulatingSaturating8BitSignedAccelerated =
            in->integerDotProductAccumulatingSaturating8BitSignedAccelerated;
         p->integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated =
            in->integerDotProductAccumulatingSaturating8BitMixedSignednessAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedUnsignedAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedSignedAccelerated;
         p->integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated =
            in->integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT: {
         VkPhysicalDeviceVertexAttributeDivisorPropertiesEXT *p = (void *)ext;
         p->maxVertexAttribDivisor = in->maxVertexAttribDivisor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR: {
         VkPhysicalDeviceVertexAttributeDivisorPropertiesKHR *p = (void *)ext;
         p->maxVertexAttribDivisor = in->maxVertexAttribDivisor;
         p->supportsNonZeroFirstInstance = in->supportsNonZeroFirstInstance;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT: {
         VkPhysicalDeviceMultiDrawPropertiesEXT *p = (void *)ext;
         p->maxMultiDrawCount = in->maxMultiDrawCount;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT: {
         VkPhysicalDeviceTransformFeedbackPropertiesEXT *p = (void *)ext;
         p->maxTransformFeedbackStreams = in->maxTransformFeedbackStreams;
         p->maxTransformFeedbackBuffers = in->maxTransformFeedbackBuffers;
         p->maxTransformFeedbackBufferSize = in->maxTransformFeedbackBufferSize;
         p->maxTransformFeedbackStreamDataSize = in->maxTransformFeedbackStreamDataSize;
         p->maxTransformFeedbackBufferDataSize = in->maxTransformFeedbackBufferDataSize;
         p->maxTransformFeedbackBufferDataStride = in->maxTransformFeedbackBufferDataStride;
         p->transformFeedbackQueries = in->transformFeedbackQueries;
         p->transformFeedbackStreamsLinesTriangles = in->transformFeedbackStreamsLinesTriangles;
         p->transformFeedbackRasterizationStreamSelect = in->transformFeedbackRasterizationStreamSelect;
         p->transformFeedbackDraw = in->transformFeedbackDraw;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT: {
         VkPhysicalDeviceProvokingVertexPropertiesEXT *p = (void *)ext;
         p->provokingVertexModePerPipeline = in->provokingVertexModePerPipeline;
         p->transformFeedbackPreservesTriangleFanProvokingVertex =
            in->transformFeedbackPreservesTriangleFanProvokingVertex;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_PROPERTIES: {
         VkPhysicalDeviceTexelBufferAlignmentProperties *p =
            (VkPhysicalDeviceTexelBufferAlignmentProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->storageTexelBufferOffsetAlignmentBytes = LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT;
         p->uniformTexelBufferOffsetAlignmentBytes = LOONGGPU_TEXEL_BUFFER_OFFSET_ALIGNMENT;
         p->storageTexelBufferOffsetSingleTexelAlignment = true;
         p->uniformTexelBufferOffsetSingleTexelAlignment = true;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES: {
         VkPhysicalDevicePointClippingProperties *p =
            (VkPhysicalDevicePointClippingProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_PROPERTIES: {
         VkPhysicalDeviceProtectedMemoryProperties *p =
            (VkPhysicalDeviceProtectedMemoryProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->protectedNoFault = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES: {
         VkPhysicalDeviceIDProperties *p =
            (VkPhysicalDeviceIDProperties *)ext;

         memset(p, 0, sizeof(*p));
         memcpy(p->deviceUUID, in->deviceUUID, sizeof(p->deviceUUID));
         memcpy(p->driverUUID, in->driverUUID, sizeof(p->driverUUID));
         p->sType = sType;
         p->pNext = pNext;
         p->deviceNodeMask = 0;
         p->deviceLUIDValid = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES: {
         VkPhysicalDeviceMultiviewProperties *p =
            (VkPhysicalDeviceMultiviewProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->maxMultiviewViewCount = LOONGGPU_MAX_MULTIVIEW_VIEWS;
         p->maxMultiviewInstanceIndex = UINT32_MAX;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES: {
         VkPhysicalDeviceMaintenance4Properties *p =
            (VkPhysicalDeviceMaintenance4Properties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->maxBufferSize = LOONGGPU_MAX_BUFFER_SIZE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_PROPERTIES_KHR:
         ((VkPhysicalDeviceComputeShaderDerivativesPropertiesKHR *)ext)->meshAndTaskShaderDerivatives = VK_FALSE;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR:
         ((VkPhysicalDeviceCooperativeMatrixPropertiesKHR *)ext)->cooperativeMatrixSupportedStages =
            pdev->vk.supported_features.cooperativeMatrix ? VK_SHADER_STAGE_COMPUTE_BIT : 0;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: {
         VkPhysicalDeviceSubgroupProperties *p =
            (VkPhysicalDeviceSubgroupProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->subgroupSize = LCO_ABI_WAVE_SIZE;
         p->supportedStages = loonggpu_subgroup_stages(pdev);
         p->supportedOperations = LOONGGPU_SUBGROUP_OPERATIONS;
         p->quadOperationsInAllStages = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: {
         VkPhysicalDeviceSubgroupSizeControlProperties *p =
            (VkPhysicalDeviceSubgroupSizeControlProperties *)ext;

         *p = loonggpu_subgroup_size_properties(pdev);
         p->pNext = pNext;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES: {
         VkPhysicalDeviceMaintenance3Properties *p =
            (VkPhysicalDeviceMaintenance3Properties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->maxPerSetDescriptors = LOONGGPU_DESCRIPTOR_SLOTS;
         p->maxMemoryAllocationSize = 1ull << 30;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES: {
         VkPhysicalDeviceInlineUniformBlockProperties *p =
            (VkPhysicalDeviceInlineUniformBlockProperties *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->maxInlineUniformBlockSize = LOONGGPU_MAX_INLINE_BLOCK_SIZE;
         p->maxPerStageDescriptorInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxDescriptorSetInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         p->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = LOONGGPU_MAX_INLINE_BLOCKS;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_PROPERTIES_EXT: {
         VkPhysicalDeviceMapMemoryPlacedPropertiesEXT *p = (void *)ext;
         p->minPlacedMemoryMapAlignment = in->minPlacedMemoryMapAlignment;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_KHR: {
         VkPhysicalDeviceRobustness2PropertiesKHR *p = (void *)ext;
         p->robustStorageBufferAccessSizeAlignment = 4;
         p->robustUniformBufferAccessSizeAlignment = 4;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES: {
         VkPhysicalDeviceMaintenance5Properties *p = (void *)ext;
         *p = (VkPhysicalDeviceMaintenance5Properties){ .sType = ext->sType, .pNext = ext->pNext };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES: {
         VkPhysicalDeviceMaintenance6Properties *p = (void *)ext;
         *p = (VkPhysicalDeviceMaintenance6Properties){ .sType = ext->sType, .pNext = ext->pNext };
         break;
      }
      default:
         break;
      }
   }
}

static size_t
promoted_feature_size(VkStructureType sType)
{
   switch (sType) {
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES:
      return sizeof(VkPhysicalDevice8BitStorageFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES:
      return sizeof(VkPhysicalDeviceBufferDeviceAddressFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES:
      return sizeof(VkPhysicalDeviceDescriptorIndexingFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES:
      return sizeof(VkPhysicalDeviceHostQueryResetFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES:
      return sizeof(VkPhysicalDeviceImageRobustnessFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES:
      return sizeof(VkPhysicalDeviceImagelessFramebufferFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES:
      return sizeof(VkPhysicalDeviceInlineUniformBlockFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES:
      return sizeof(VkPhysicalDevicePrivateDataFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES:
      return sizeof(VkPhysicalDeviceProtectedMemoryFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES:
      return sizeof(VkPhysicalDeviceSamplerYcbcrConversionFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES:
      return sizeof(VkPhysicalDeviceScalarBlockLayoutFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES:
      return sizeof(VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES:
      return sizeof(VkPhysicalDeviceShaderAtomicInt64Features);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES:
      return sizeof(VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES:
      return sizeof(VkPhysicalDeviceShaderFloat16Int8Features);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES:
      return sizeof(VkPhysicalDeviceShaderIntegerDotProductFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES:
      return sizeof(VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES:
      return sizeof(VkPhysicalDeviceShaderTerminateInvocationFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES:
      return sizeof(VkPhysicalDeviceSubgroupSizeControlFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES:
      return sizeof(VkPhysicalDeviceTextureCompressionASTCHDRFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES:
      return sizeof(VkPhysicalDeviceTimelineSemaphoreFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES:
      return sizeof(VkPhysicalDeviceUniformBufferStandardLayoutFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES:
      return sizeof(VkPhysicalDeviceVulkanMemoryModelFeatures);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR:
      return sizeof(VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR);
   case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES:
      return sizeof(VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures);
   default:
      return 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                                     VkPhysicalDeviceProperties *pProperties)
{
   VkPhysicalDeviceProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
   };
   loonggpu_GetPhysicalDeviceProperties2(physicalDevice, &props);
   *pProperties = props.properties;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceFeatures2(VkPhysicalDevice physicalDevice,
                                    VkPhysicalDeviceFeatures2 *pFeatures)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);

   memset(&pFeatures->features, 0, sizeof(pFeatures->features));

   /*
    * The indirect-draw features this driver actually implements: it expands one
    * vkCmdDrawIndirect into individual draws at execution (multiDrawIndirect),
    * and passes firstInstance through (drawIndirectFirstInstance).
    * maxDrawIndirectCount is the per-command count, not recording or batch
    * capacity; the uint32_t count is streamed through reusable managed slots.
    * Everything else stays false: an unimplemented feature that is advertised
    * lets an application take a path the driver then refuses.
    */
   pFeatures->features.multiDrawIndirect = VK_TRUE;
   pFeatures->features.fullDrawIndexUint32 = pdev->vk.supported_features.fullDrawIndexUint32;
   pFeatures->features.multiViewport = pdev->vk.supported_features.multiViewport;
   pFeatures->features.drawIndirectFirstInstance = VK_TRUE;
   pFeatures->features.occlusionQueryPrecise = VK_TRUE;
   pFeatures->features.pipelineStatisticsQuery = VK_TRUE;
   /* Secondary draws inherit the occlusion state of the executing primary. */
   pFeatures->features.inheritedQueries = VK_TRUE;
   pFeatures->features.imageCubeArray = VK_TRUE;
   pFeatures->features.textureCompressionETC2 = VK_TRUE;
   pFeatures->features.textureCompressionASTC_LDR = VK_TRUE;
   pFeatures->features.textureCompressionBC = VK_TRUE;
   pFeatures->features.geometryShader = pdev->vk.supported_features.geometryShader;
   pFeatures->features.shaderTessellationAndGeometryPointSize =
      pdev->vk.supported_features.shaderTessellationAndGeometryPointSize;
   pFeatures->features.depthBiasClamp = VK_TRUE;
   pFeatures->features.variableMultisampleRate = pdev->vk.supported_features.variableMultisampleRate;
   pFeatures->features.shaderStorageImageMultisample = pdev->vk.supported_features.shaderStorageImageMultisample;
   pFeatures->features.depthBounds = pdev->vk.supported_features.depthBounds;
   pFeatures->features.samplerAnisotropy = pdev->vk.supported_features.samplerAnisotropy;
   pFeatures->features.depthClamp = VK_TRUE;
   pFeatures->features.alphaToOne = VK_TRUE;
   pFeatures->features.independentBlend = VK_TRUE;
   pFeatures->features.logicOp = VK_TRUE;
   pFeatures->features.dualSrcBlend = VK_TRUE;
   pFeatures->features.sampleRateShading = VK_TRUE;
   pFeatures->features.fragmentStoresAndAtomics = VK_TRUE;
   pFeatures->features.vertexPipelineStoresAndAtomics = VK_TRUE;
   pFeatures->features.shaderImageGatherExtended = VK_TRUE;
   pFeatures->features.shaderResourceResidency = pdev->vk.supported_features.shaderResourceResidency;
   pFeatures->features.shaderResourceMinLod = pdev->vk.supported_features.shaderResourceMinLod;
   pFeatures->features.shaderStorageImageReadWithoutFormat = pdev->vk.supported_features.shaderStorageImageReadWithoutFormat;
   pFeatures->features.shaderStorageImageWriteWithoutFormat = pdev->vk.supported_features.shaderStorageImageWriteWithoutFormat;
   pFeatures->features.shaderStorageImageExtendedFormats = VK_TRUE;
   pFeatures->features.shaderInt16 = pdev->vk.supported_features.shaderInt16;
   pFeatures->features.shaderInt64 = pdev->vk.supported_features.shaderInt64;
   pFeatures->features.shaderFloat64 = pdev->vk.supported_features.shaderFloat64;
   pFeatures->features.shaderUniformBufferArrayDynamicIndexing = VK_TRUE;
   pFeatures->features.shaderSampledImageArrayDynamicIndexing = VK_TRUE;
   pFeatures->features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
   pFeatures->features.shaderStorageImageArrayDynamicIndexing = VK_TRUE;
   pFeatures->features.wideLines = VK_TRUE;
   pFeatures->features.largePoints = VK_TRUE;
   pFeatures->features.shaderClipDistance = VK_TRUE;
   pFeatures->features.shaderCullDistance = VK_TRUE;
   pFeatures->features.fillModeNonSolid = VK_TRUE;
   pFeatures->features.robustBufferAccess = VK_TRUE;
   pFeatures->features.sparseResidencyImage2D = pdev->vk.supported_features.sparseResidencyImage2D;
   pFeatures->features.sparseResidencyImage3D = pdev->vk.supported_features.sparseResidencyImage3D;
   pFeatures->features.sparseResidency4Samples = pdev->vk.supported_features.sparseResidency4Samples;
   pFeatures->features.sparseBinding = pdev->vk.supported_features.sparseBinding;
   pFeatures->features.sparseResidencyBuffer = pdev->vk.supported_features.sparseResidencyBuffer;
   pFeatures->features.sparseResidencyAliased = pdev->vk.supported_features.sparseResidencyAliased;

   vk_foreach_struct(ext, pFeatures->pNext) {
      const struct vk_features *f = &pdev->vk.supported_features;
      VkStructureType sType = ext->sType;
      void *pNext = ext->pNext;

      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
         VkPhysicalDeviceVulkan11Features *p =
            (VkPhysicalDeviceVulkan11Features *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->samplerYcbcrConversion = true;
         p->shaderDrawParameters = f->shaderDrawParameters;
         p->storageBuffer16BitAccess = f->storageBuffer16BitAccess;
         p->uniformAndStorageBuffer16BitAccess = f->uniformAndStorageBuffer16BitAccess;
         p->storagePushConstant16 = f->storagePushConstant16;
         p->storageInputOutput16 = f->storageInputOutput16;
         p->variablePointersStorageBuffer = f->variablePointersStorageBuffer;
         p->variablePointers = f->variablePointers;
         p->multiview = f->multiview;
         p->multiviewGeometryShader = f->multiviewGeometryShader;
         p->multiviewTessellationShader = f->multiviewTessellationShader;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: {
         VkPhysicalDevice8BitStorageFeatures *p = (void *)ext;
         p->storageBuffer8BitAccess = f->storageBuffer8BitAccess;
         p->uniformAndStorageBuffer8BitAccess = f->uniformAndStorageBuffer8BitAccess;
         p->storagePushConstant8 = f->storagePushConstant8;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
         VkPhysicalDevice16BitStorageFeatures *p = (void *)ext;
         p->storageBuffer16BitAccess = f->storageBuffer16BitAccess;
         p->uniformAndStorageBuffer16BitAccess = f->uniformAndStorageBuffer16BitAccess;
         p->storagePushConstant16 = f->storagePushConstant16;
         p->storageInputOutput16 = f->storageInputOutput16;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES: {
         VkPhysicalDeviceShaderDrawParametersFeatures *p = (void *)ext;
         p->shaderDrawParameters = f->shaderDrawParameters;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR: {
         VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR *p = (void *)ext;
         p->vertexAttributeInstanceRateDivisor = f->vertexAttributeInstanceRateDivisor;
         p->vertexAttributeInstanceRateZeroDivisor = f->vertexAttributeInstanceRateZeroDivisor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: {
         VkPhysicalDeviceConditionalRenderingFeaturesEXT *p = (void *)ext;
         p->conditionalRendering = f->conditionalRendering;
         p->inheritedConditionalRendering = f->inheritedConditionalRendering;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT: {
         VkPhysicalDeviceMultiDrawFeaturesEXT *p = (void *)ext;
         p->multiDraw = f->multiDraw;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT: {
         VkPhysicalDeviceDepthBiasControlFeaturesEXT *p = (void *)ext;
         p->depthBiasControl = f->depthBiasControl;
         p->depthBiasExact = f->depthBiasExact;
         p->leastRepresentableValueForceUnormRepresentation = f->leastRepresentableValueForceUnormRepresentation;
         p->floatRepresentation = f->floatRepresentation;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_CONTROL_FEATURES_EXT: {
         VkPhysicalDeviceDepthClampControlFeaturesEXT *p = (void *)ext;
         p->depthClampControl = f->depthClampControl;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_KHR: {
         VkPhysicalDeviceDepthClampZeroOneFeaturesKHR *p = (void *)ext;
         p->depthClampZeroOne = f->depthClampZeroOne;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT: {
         VkPhysicalDeviceNonSeamlessCubeMapFeaturesEXT *p = (void *)ext;
         p->nonSeamlessCubeMap = f->nonSeamlessCubeMap;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT: {
         VkPhysicalDeviceDepthClipEnableFeaturesEXT *p = (void *)ext;
         p->depthClipEnable = f->depthClipEnable;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT: {
         VkPhysicalDeviceDepthClipControlFeaturesEXT *p = (void *)ext;
         p->depthClipControl = f->depthClipControl;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT: {
         VkPhysicalDevicePrimitivesGeneratedQueryFeaturesEXT *p = (void *)ext;
         p->primitivesGeneratedQuery = f->primitivesGeneratedQuery;
         p->primitivesGeneratedQueryWithRasterizerDiscard = f->primitivesGeneratedQueryWithRasterizerDiscard;
         p->primitivesGeneratedQueryWithNonZeroStreams = f->primitivesGeneratedQueryWithNonZeroStreams;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT: {
         VkPhysicalDeviceTransformFeedbackFeaturesEXT *p = (void *)ext;
         p->transformFeedback = f->transformFeedback;
         p->geometryStreams = f->geometryStreams;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: {
         VkPhysicalDeviceProvokingVertexFeaturesEXT *p = (void *)ext;
         p->provokingVertexLast = f->provokingVertexLast;
         p->transformFeedbackPreservesProvokingVertex = f->transformFeedbackPreservesProvokingVertex;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT: {
         VkPhysicalDeviceColorWriteEnableFeaturesEXT *p = (void *)ext;
         p->colorWriteEnable = f->colorWriteEnable;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_RESTART_INDEX_FEATURES_EXT: {
         VkPhysicalDevicePrimitiveRestartIndexFeaturesEXT *p = (void *)ext;
         p->primitiveRestartIndex = f->primitiveRestartIndex;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: {
         VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT *p = (void *)ext;
         p->primitiveTopologyListRestart = f->primitiveTopologyListRestart;
         p->primitiveTopologyPatchListRestart = f->primitiveTopologyPatchListRestart;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES: {
         VkPhysicalDeviceIndexTypeUint8Features *p = (void *)ext;
         p->indexTypeUint8 = f->indexTypeUint8;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT: {
         VkPhysicalDevice4444FormatsFeaturesEXT *p = (void *)ext;
         p->formatA4R4G4B4 = f->formatA4R4G4B4;
         p->formatA4B4G4R4 = f->formatA4B4G4R4;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT:
         ((VkPhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT *)ext)->ycbcr2plane444Formats =
            f->ycbcr2plane444Formats;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES:
         ((VkPhysicalDeviceSamplerYcbcrConversionFeatures *)ext)->samplerYcbcrConversion = true;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES: {
         VkPhysicalDeviceVariablePointersFeatures *p = (void *)ext;
         p->variablePointersStorageBuffer = f->variablePointersStorageBuffer;
         p->variablePointers = f->variablePointers;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTIVIEW_FEATURES: {
         VkPhysicalDeviceMultiviewFeatures *p = (void *)ext;
         p->multiview = f->multiview;
         p->multiviewGeometryShader = f->multiviewGeometryShader;
         p->multiviewTessellationShader = f->multiviewTessellationShader;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
         VkPhysicalDeviceVulkanMemoryModelFeatures *p = (void *)ext;
         p->vulkanMemoryModel = f->vulkanMemoryModel;
         p->vulkanMemoryModelDeviceScope = f->vulkanMemoryModelDeviceScope;
         p->vulkanMemoryModelAvailabilityVisibilityChains = f->vulkanMemoryModelAvailabilityVisibilityChains;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES: {
         VkPhysicalDeviceDescriptorIndexingFeatures *p = (void *)ext;
         *p = (VkPhysicalDeviceDescriptorIndexingFeatures) {
            .sType = sType, .pNext = pNext,
            .runtimeDescriptorArray = f->runtimeDescriptorArray,
            .shaderUniformBufferArrayNonUniformIndexing = f->shaderUniformBufferArrayNonUniformIndexing,
            .shaderSampledImageArrayNonUniformIndexing = f->shaderSampledImageArrayNonUniformIndexing,
            .shaderInputAttachmentArrayNonUniformIndexing = f->shaderInputAttachmentArrayNonUniformIndexing,
            .shaderStorageImageArrayNonUniformIndexing = f->shaderStorageImageArrayNonUniformIndexing,
            .shaderStorageBufferArrayNonUniformIndexing = f->shaderStorageBufferArrayNonUniformIndexing,
            .shaderInputAttachmentArrayDynamicIndexing = f->shaderInputAttachmentArrayDynamicIndexing,
            .shaderUniformTexelBufferArrayDynamicIndexing = f->shaderUniformTexelBufferArrayDynamicIndexing,
            .shaderUniformTexelBufferArrayNonUniformIndexing = f->shaderUniformTexelBufferArrayNonUniformIndexing,
            .shaderStorageTexelBufferArrayDynamicIndexing = f->shaderStorageTexelBufferArrayDynamicIndexing,
            .shaderStorageTexelBufferArrayNonUniformIndexing = f->shaderStorageTexelBufferArrayNonUniformIndexing,
            .descriptorBindingUniformBufferUpdateAfterBind = f->descriptorBindingUniformBufferUpdateAfterBind,
            .descriptorBindingSampledImageUpdateAfterBind = f->descriptorBindingSampledImageUpdateAfterBind,
            .descriptorBindingStorageImageUpdateAfterBind = f->descriptorBindingStorageImageUpdateAfterBind,
            .descriptorBindingStorageBufferUpdateAfterBind = f->descriptorBindingStorageBufferUpdateAfterBind,
            .descriptorBindingUniformTexelBufferUpdateAfterBind = f->descriptorBindingUniformTexelBufferUpdateAfterBind,
            .descriptorBindingStorageTexelBufferUpdateAfterBind = f->descriptorBindingStorageTexelBufferUpdateAfterBind,
            .descriptorBindingUpdateUnusedWhilePending = f->descriptorBindingUpdateUnusedWhilePending,
            .descriptorBindingPartiallyBound = f->descriptorBindingPartiallyBound,
            .descriptorBindingVariableDescriptorCount = f->descriptorBindingVariableDescriptorCount,
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: {
         VkPhysicalDeviceVulkan12Features *p =
            (VkPhysicalDeviceVulkan12Features *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->storageBuffer8BitAccess = f->storageBuffer8BitAccess;
         p->uniformAndStorageBuffer8BitAccess = f->uniformAndStorageBuffer8BitAccess;
         p->storagePushConstant8 = f->storagePushConstant8;
         p->timelineSemaphore = f->timelineSemaphore;
         p->samplerFilterMinmax = f->samplerFilterMinmax;
         p->samplerMirrorClampToEdge = f->samplerMirrorClampToEdge;
         p->drawIndirectCount = f->drawIndirectCount;
         p->bufferDeviceAddress = f->bufferDeviceAddress;
         p->bufferDeviceAddressCaptureReplay = f->bufferDeviceAddressCaptureReplay;
         p->shaderBufferInt64Atomics = f->shaderBufferInt64Atomics;
         p->shaderOutputLayer = f->shaderOutputLayer;
         p->shaderOutputViewportIndex = f->shaderOutputViewportIndex;
         p->descriptorIndexing = f->descriptorIndexing;
         p->runtimeDescriptorArray = f->runtimeDescriptorArray;
         p->shaderUniformBufferArrayNonUniformIndexing = f->shaderUniformBufferArrayNonUniformIndexing;
         p->shaderSampledImageArrayNonUniformIndexing = f->shaderSampledImageArrayNonUniformIndexing;
         p->shaderInputAttachmentArrayNonUniformIndexing = f->shaderInputAttachmentArrayNonUniformIndexing;
         p->shaderStorageImageArrayNonUniformIndexing = f->shaderStorageImageArrayNonUniformIndexing;
         p->shaderStorageBufferArrayNonUniformIndexing = f->shaderStorageBufferArrayNonUniformIndexing;
         p->shaderInputAttachmentArrayDynamicIndexing = f->shaderInputAttachmentArrayDynamicIndexing;
         p->shaderUniformTexelBufferArrayDynamicIndexing = f->shaderUniformTexelBufferArrayDynamicIndexing;
         p->shaderUniformTexelBufferArrayNonUniformIndexing = f->shaderUniformTexelBufferArrayNonUniformIndexing;
         p->shaderStorageTexelBufferArrayDynamicIndexing = f->shaderStorageTexelBufferArrayDynamicIndexing;
         p->shaderStorageTexelBufferArrayNonUniformIndexing = f->shaderStorageTexelBufferArrayNonUniformIndexing;
         p->descriptorBindingUniformBufferUpdateAfterBind = f->descriptorBindingUniformBufferUpdateAfterBind;
         p->descriptorBindingSampledImageUpdateAfterBind = f->descriptorBindingSampledImageUpdateAfterBind;
         p->descriptorBindingStorageImageUpdateAfterBind = f->descriptorBindingStorageImageUpdateAfterBind;
         p->descriptorBindingStorageBufferUpdateAfterBind = f->descriptorBindingStorageBufferUpdateAfterBind;
         p->descriptorBindingUniformTexelBufferUpdateAfterBind = f->descriptorBindingUniformTexelBufferUpdateAfterBind;
         p->descriptorBindingStorageTexelBufferUpdateAfterBind = f->descriptorBindingStorageTexelBufferUpdateAfterBind;
         p->descriptorBindingUpdateUnusedWhilePending = f->descriptorBindingUpdateUnusedWhilePending;
         p->descriptorBindingPartiallyBound = f->descriptorBindingPartiallyBound;
         p->descriptorBindingVariableDescriptorCount = f->descriptorBindingVariableDescriptorCount;
         p->shaderFloat16 = f->shaderFloat16;
         p->shaderInt8 = f->shaderInt8;
         p->shaderSharedInt64Atomics = f->shaderSharedInt64Atomics;
         p->hostQueryReset = f->hostQueryReset;
         p->scalarBlockLayout = f->scalarBlockLayout;
         p->uniformBufferStandardLayout = f->uniformBufferStandardLayout;
         p->imagelessFramebuffer = f->imagelessFramebuffer;
         p->separateDepthStencilLayouts = f->separateDepthStencilLayouts;
         p->shaderSubgroupExtendedTypes = f->shaderSubgroupExtendedTypes;
         p->subgroupBroadcastDynamicId = f->subgroupBroadcastDynamicId;
         p->vulkanMemoryModel = f->vulkanMemoryModel;
         p->vulkanMemoryModelDeviceScope = f->vulkanMemoryModelDeviceScope;
         p->vulkanMemoryModelAvailabilityVisibilityChains = f->vulkanMemoryModelAvailabilityVisibilityChains;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES: {
         VkPhysicalDeviceTextureCompressionASTCHDRFeatures *p = (void *)ext;
         p->textureCompressionASTC_HDR = f->textureCompressionASTC_HDR;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
         VkPhysicalDeviceVulkan13Features *p =
            (VkPhysicalDeviceVulkan13Features *)ext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->textureCompressionASTC_HDR = f->textureCompressionASTC_HDR;
         p->synchronization2 = f->synchronization2;
         p->dynamicRendering = f->dynamicRendering;
         p->pipelineCreationCacheControl = f->pipelineCreationCacheControl;
         p->privateData = f->privateData;
         p->shaderIntegerDotProduct = f->shaderIntegerDotProduct;
         p->shaderTerminateInvocation = f->shaderTerminateInvocation;
         p->shaderDemoteToHelperInvocation = f->shaderDemoteToHelperInvocation;
         p->subgroupSizeControl = f->subgroupSizeControl;
         p->computeFullSubgroups = f->computeFullSubgroups;
         p->robustImageAccess = f->robustImageAccess;
         p->inlineUniformBlock = f->inlineUniformBlock;
         p->descriptorBindingInlineUniformBlockUpdateAfterBind = f->descriptorBindingInlineUniformBlockUpdateAfterBind;
         p->maintenance4 = f->maintenance4;
         p->shaderZeroInitializeWorkgroupMemory =
            f->shaderZeroInitializeWorkgroupMemory;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
         VkPhysicalDeviceBufferDeviceAddressFeatures *p = (void *)ext;
         p->bufferDeviceAddress = f->bufferDeviceAddress;
         p->bufferDeviceAddressCaptureReplay = f->bufferDeviceAddressCaptureReplay;
         p->bufferDeviceAddressMultiDevice = f->bufferDeviceAddressMultiDevice;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES: {
         VkPhysicalDeviceHostQueryResetFeatures *p =
            (VkPhysicalDeviceHostQueryResetFeatures *)ext;
         p->hostQueryReset = f->hostQueryReset;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
         VkPhysicalDeviceShaderFloat16Int8Features *p = (void *)ext;
         p->shaderFloat16 = f->shaderFloat16;
         p->shaderInt8 = f->shaderInt8;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
         VkPhysicalDeviceTimelineSemaphoreFeatures *p =
            (VkPhysicalDeviceTimelineSemaphoreFeatures *)ext;
         p->timelineSemaphore = f->timelineSemaphore;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES: {
         VkPhysicalDeviceScalarBlockLayoutFeatures *p = (void *)ext;
         p->scalarBlockLayout = f->scalarBlockLayout;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES: {
         VkPhysicalDeviceUniformBufferStandardLayoutFeatures *p = (void *)ext;
         p->uniformBufferStandardLayout = f->uniformBufferStandardLayout;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES: {
         VkPhysicalDeviceImagelessFramebufferFeatures *p = (void *)ext;
         p->imagelessFramebuffer = f->imagelessFramebuffer;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES: {
         VkPhysicalDeviceSeparateDepthStencilLayoutsFeatures *p = (void *)ext;
         p->separateDepthStencilLayouts = f->separateDepthStencilLayouts;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES: {
         VkPhysicalDeviceShaderSubgroupExtendedTypesFeatures *p = (void *)ext;
         p->shaderSubgroupExtendedTypes = f->shaderSubgroupExtendedTypes;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES: {
         VkPhysicalDevicePipelineCreationCacheControlFeatures *p =
            (VkPhysicalDevicePipelineCreationCacheControlFeatures *)ext;
         p->pipelineCreationCacheControl = f->pipelineCreationCacheControl;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES: {
         VkPhysicalDevicePrivateDataFeatures *p = (void *)ext;
         p->privateData = f->privateData;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES: {
         VkPhysicalDeviceShaderAtomicInt64Features *p = (void *)ext;
         p->shaderSharedInt64Atomics = f->shaderSharedInt64Atomics;
         p->shaderBufferInt64Atomics = f->shaderBufferInt64Atomics;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: {
         VkPhysicalDeviceShaderIntegerDotProductFeatures *p = (void *)ext;
         p->shaderIntegerDotProduct = f->shaderIntegerDotProduct;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES: {
         VkPhysicalDeviceShaderTerminateInvocationFeatures *p = (void *)ext;
         p->shaderTerminateInvocation = f->shaderTerminateInvocation;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR: {
         VkPhysicalDeviceShaderExpectAssumeFeaturesKHR *p = (void *)ext;
         p->shaderExpectAssume = f->shaderExpectAssume;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT: {
         VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT *p = (void *)ext;
         p->shaderReplicatedComposites = f->shaderReplicatedComposites;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES: {
         VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures *p = (void *)ext;
         p->shaderDemoteToHelperInvocation = f->shaderDemoteToHelperInvocation;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR: {
         VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR *p = (void *)ext;
         p->computeDerivativeGroupQuads = f->computeDerivativeGroupQuads;
         p->computeDerivativeGroupLinear = f->computeDerivativeGroupLinear;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR: {
         VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR *p = (void *)ext;
         p->shaderSubgroupUniformControlFlow = f->shaderSubgroupUniformControlFlow;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
         VkPhysicalDeviceCooperativeMatrixFeaturesKHR *p = (void *)ext;
         p->cooperativeMatrix = f->cooperativeMatrix;
         p->cooperativeMatrixRobustBufferAccess = VK_FALSE;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR: {
         VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR *p = (void *)ext;
         p->workgroupMemoryExplicitLayout = f->workgroupMemoryExplicitLayout;
         p->workgroupMemoryExplicitLayoutScalarBlockLayout = f->workgroupMemoryExplicitLayoutScalarBlockLayout;
         p->workgroupMemoryExplicitLayout8BitAccess = f->workgroupMemoryExplicitLayout8BitAccess;
         p->workgroupMemoryExplicitLayout16BitAccess = f->workgroupMemoryExplicitLayout16BitAccess;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES: {
         VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures *p = (void *)ext;
         p->shaderZeroInitializeWorkgroupMemory =
            f->shaderZeroInitializeWorkgroupMemory;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES: {
         VkPhysicalDeviceDynamicRenderingFeatures *p =
            (VkPhysicalDeviceDynamicRenderingFeatures *)ext;

         p->sType = sType;
         p->pNext = pNext;
         p->dynamicRendering = f->dynamicRendering;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: {
         VkPhysicalDeviceSubgroupSizeControlFeatures *p = (void *)ext;
         p->subgroupSizeControl = f->subgroupSizeControl;
         p->computeFullSubgroups = f->computeFullSubgroups;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES: {
         VkPhysicalDeviceInlineUniformBlockFeatures *p = (void *)ext;
         p->inlineUniformBlock = f->inlineUniformBlock;
         p->descriptorBindingInlineUniformBlockUpdateAfterBind = f->descriptorBindingInlineUniformBlockUpdateAfterBind;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR: {
         VkPhysicalDeviceGlobalPriorityQueryFeaturesKHR *p = (void *)ext;
         p->globalPriorityQuery = f->globalPriorityQuery;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT: {
         VkPhysicalDeviceMemoryPriorityFeaturesEXT *p = (void *)ext;
         p->memoryPriority = f->memoryPriority;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT: {
         VkPhysicalDeviceDeviceMemoryReportFeaturesEXT *p = (void *)ext;
         p->deviceMemoryReport = f->deviceMemoryReport;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_7_FEATURES_KHR: {
         VkPhysicalDeviceMaintenance7FeaturesKHR *p = (void *)ext;
         p->maintenance7 = f->maintenance7;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT: {
         VkPhysicalDeviceNestedCommandBufferFeaturesEXT *p = (void *)ext;
         p->nestedCommandBuffer = f->nestedCommandBuffer;
         p->nestedCommandBufferRendering = f->nestedCommandBufferRendering;
         p->nestedCommandBufferSimultaneousUse = f->nestedCommandBufferSimultaneousUse;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT: {
         VkPhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT *p = (void *)ext;
         p->attachmentFeedbackLoopLayout = f->attachmentFeedbackLoopLayout;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT: {
         VkPhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT *p = (void *)ext;
         p->attachmentFeedbackLoopDynamicState = f->attachmentFeedbackLoopDynamicState;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT: {
         VkPhysicalDeviceImage2DViewOf3DFeaturesEXT *p = (void *)ext;
         p->image2DViewOf3D = f->image2DViewOf3D;
         p->sampler2DViewOf3D = f->sampler2DViewOf3D;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT: {
         VkPhysicalDeviceImageSlicedViewOf3DFeaturesEXT *p = (void *)ext;
         p->imageSlicedViewOf3D = f->imageSlicedViewOf3D;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES: {
         VkPhysicalDeviceImageRobustnessFeatures *p = (void *)ext;
         p->robustImageAccess = f->robustImageAccess;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: {
         VkPhysicalDeviceExtendedDynamicState3FeaturesEXT *p = (void *)ext;
         *p = (VkPhysicalDeviceExtendedDynamicState3FeaturesEXT) {
            .sType = sType, .pNext = pNext,
            .extendedDynamicState3AlphaToCoverageEnable = f->extendedDynamicState3AlphaToCoverageEnable,
            .extendedDynamicState3DepthClipEnable = f->extendedDynamicState3DepthClipEnable,
            .extendedDynamicState3DepthClampEnable = f->extendedDynamicState3DepthClampEnable,
            .extendedDynamicState3RasterizationSamples = f->extendedDynamicState3RasterizationSamples,
            .extendedDynamicState3SampleMask = f->extendedDynamicState3SampleMask,
            .extendedDynamicState3AlphaToOneEnable = f->extendedDynamicState3AlphaToOneEnable,
            .extendedDynamicState3ColorBlendEquation = f->extendedDynamicState3ColorBlendEquation,
            .extendedDynamicState3ColorBlendEnable = f->extendedDynamicState3ColorBlendEnable,
            .extendedDynamicState3LogicOpEnable = f->extendedDynamicState3LogicOpEnable,
            .extendedDynamicState3ColorWriteMask = f->extendedDynamicState3ColorWriteMask,
            .extendedDynamicState3PolygonMode = f->extendedDynamicState3PolygonMode,
            .extendedDynamicState3DepthClipNegativeOneToOne = f->extendedDynamicState3DepthClipNegativeOneToOne,
            .extendedDynamicState3ProvokingVertexMode = f->extendedDynamicState3ProvokingVertexMode,
         };
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: {
         VkPhysicalDeviceExtendedDynamicState2FeaturesEXT *p = (void *)ext;
         p->extendedDynamicState2 = f->extendedDynamicState2;
         p->extendedDynamicState2LogicOp = f->extendedDynamicState2LogicOp;
         p->extendedDynamicState2PatchControlPoints = f->extendedDynamicState2PatchControlPoints;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT: {
         VkPhysicalDeviceTexelBufferAlignmentFeaturesEXT *p = (void *)ext;
         p->texelBufferAlignment = f->texelBufferAlignment;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT: {
         VkPhysicalDeviceExtendedDynamicStateFeaturesEXT *p = (void *)ext;
         p->extendedDynamicState = f->extendedDynamicState;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: {
         VkPhysicalDeviceSynchronization2Features *p =
            (VkPhysicalDeviceSynchronization2Features *)ext;

         p->sType = sType;
         p->pNext = pNext;
         p->synchronization2 = f->synchronization2;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES: {
         VkPhysicalDeviceMaintenance4Features *p =
            (VkPhysicalDeviceMaintenance4Features *)ext;

         p->sType = sType;
         p->pNext = pNext;
         p->maintenance4 = f->maintenance4;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT: {
         VkPhysicalDeviceMapMemoryPlacedFeaturesEXT *p = (void *)ext;
         p->memoryMapPlaced = f->memoryMapPlaced;
         p->memoryMapRangePlaced = f->memoryMapRangePlaced;
         p->memoryUnmapReserve = f->memoryUnmapReserve;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR: {
         VkPhysicalDeviceRobustness2FeaturesKHR *p = (void *)ext;
         p->robustBufferAccess2 = f->robustBufferAccess2;
         p->robustImageAccess2 = f->robustImageAccess2;
         p->nullDescriptor = f->nullDescriptor;
         break;
      }
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES:
         ((VkPhysicalDeviceMaintenance5Features *)ext)->maintenance5 = f->maintenance5;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES:
         ((VkPhysicalDeviceMaintenance6Features *)ext)->maintenance6 = f->maintenance6;
         break;
      default: {
         const size_t size = promoted_feature_size(sType);

         if (size) {
            memset(ext, 0, size);
            ext->sType = sType;
            ext->pNext = pNext;
         }
         break;
      }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                                   VkPhysicalDeviceFeatures *pFeatures)
{
   VkPhysicalDeviceFeatures2 features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
   };
   loonggpu_GetPhysicalDeviceFeatures2(physicalDevice, &features);
   *pFeatures = features.features;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceFormatProperties(VkPhysicalDevice physicalDevice,
                                           VkFormat format,
                                           VkFormatProperties *pFormatProperties)
{
   VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
   };
   loonggpu_GetPhysicalDeviceFormatProperties2(physicalDevice, format, &props);
   *pFormatProperties = props.formatProperties;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceFormatProperties2(
   VkPhysicalDevice physicalDevice, VkFormat format,
   VkFormatProperties2 *pFormatProperties)
{
   struct loonggpu_image_format_info info;
   VkFormatProperties *out = &pFormatProperties->formatProperties;
   const bool storage_atomics =
      format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT;

   memset(out, 0, sizeof(*out));
   if (loonggpu_multiplanar_format(format)) {
      out->linearTilingFeatures =
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
         VK_FORMAT_FEATURE_DISJOINT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT | VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_YCBCR_CONVERSION_SEPARATE_RECONSTRUCTION_FILTER_BIT;
      out->optimalTilingFeatures = out->linearTilingFeatures;
      goto fill_properties3;
   }
   if (loonggpu_format_is_block_decoded(format)) {
      out->optimalTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
         VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
         VK_FORMAT_FEATURE_BLIT_SRC_BIT |
         VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
      goto fill_properties3;
   }
   struct loong_buffer_descriptor texel;
   if (loonggpu_texel_buffer_format(format, &texel))
      out->bufferFeatures |= VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
   if (loonggpu_storage_format_size(format))
      out->bufferFeatures |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
   if (storage_atomics)
      out->bufferFeatures |= VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT;
   if (loong_vertex_buffer_descriptor(
          vk_format_to_pipe_format(loonggpu_vertex_fetch_format(format)), &texel))
      out->bufferFeatures |= VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT;

   /* Depth formats use the depth-unit surface layout for attachments and
    * transfers. Optimal images also have aspect-specific texture views. */
   {
      uint8_t depth_format;
      uint32_t depth_block;

      if (loonggpu_format_depth_info(format, &depth_format, &depth_block)) {
         out->linearTilingFeatures =
            VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
            VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
            VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
            VK_FORMAT_FEATURE_BLIT_SRC_BIT |
            VK_FORMAT_FEATURE_BLIT_DST_BIT;
         out->optimalTilingFeatures = out->linearTilingFeatures |
                                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
         if (format != VK_FORMAT_S8_UINT)
            out->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
         goto fill_properties3;
      }
   }

   if (!loonggpu_format_image_info(format, &info))
      goto fill_properties3;

   out->linearTilingFeatures = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
   if (loonggpu_blit_format_supported(format))
      out->linearTilingFeatures |= VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                   VK_FORMAT_FEATURE_BLIT_DST_BIT;
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_R8_SRGB:
   case VK_FORMAT_R8G8_SRGB:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16_SNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16_SNORM:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16G16B16A16_SNORM:
   case VK_FORMAT_R8G8B8A8_SNORM:
   case VK_FORMAT_B8G8R8A8_SNORM:
   case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
   case VK_FORMAT_R8_SNORM:
   case VK_FORMAT_R8G8_SNORM:
   case VK_FORMAT_B5G6R5_UNORM_PACK16:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
   case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
      out->linearTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      break;
   default:
      break;
   }
   /*
    * Colour attachment is only advertised for formats whose colour-pipeline
    * encoding exists; the sampled-only image formats (R8/RG8/R16/RG16/...)
    * are valid texture formats but not render targets.
    */
   {
      uint8_t colour_format;

      if (loonggpu_format_color_hardware(format, &colour_format))
         out->linearTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
   }
   if (loonggpu_storage_image_supported(format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_LINEAR))
      out->linearTilingFeatures |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
   switch (format) {
   case VK_FORMAT_R8G8B8A8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
   case VK_FORMAT_B5G6R5_UNORM_PACK16:
   case VK_FORMAT_R5G6B5_UNORM_PACK16:
   case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
   case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
   case VK_FORMAT_B5G5R5A1_UNORM_PACK16:
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_R8G8_UNORM:
   case VK_FORMAT_R16_UNORM:
   case VK_FORMAT_R16G16_UNORM:
   case VK_FORMAT_R16G16B16A16_UNORM:
   case VK_FORMAT_R16_SFLOAT:
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
   case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
   case VK_FORMAT_R16G16_SFLOAT:
   case VK_FORMAT_R32_SFLOAT:
   case VK_FORMAT_R32G32_SFLOAT:
   case VK_FORMAT_R32G32B32A32_SFLOAT:
   case VK_FORMAT_R16G16B16A16_SFLOAT:
   case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      out->linearTilingFeatures |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
      break;
   default:
      break;
   }
   out->optimalTilingFeatures = out->linearTilingFeatures;
   if (storage_atomics)
      out->optimalTilingFeatures |= VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT;
   if (loonggpu_format_uses_expanded_color(format)) {
      if (!vk_format_is_sint(format) && !vk_format_is_uint(format))
         out->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
      out->linearTilingFeatures = 0;
   }

fill_properties3:
   if ((out->optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ||
       (vk_format_has_depth(format) && (out->optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)))
      out->optimalTilingFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_MINMAX_BIT;
   vk_foreach_struct(ext, pFormatProperties->pNext) {
      if (ext->sType == VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3) {
         VkFormatProperties3 *p = (VkFormatProperties3 *)ext;
         VkStructureType sType = ext->sType;
         void *pNext = ext->pNext;

         memset(p, 0, sizeof(*p));
         p->sType = sType;
         p->pNext = pNext;
         p->linearTilingFeatures = out->linearTilingFeatures;
         p->optimalTilingFeatures = out->optimalTilingFeatures;
         p->bufferFeatures = out->bufferFeatures;
         const VkFormatFeatureFlags2 unformatted = VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                                                   VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
         if (p->linearTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            p->linearTilingFeatures |= unformatted;
         if (p->optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            p->optimalTilingFeatures |= unformatted;
         if (p->bufferFeatures & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT)
            p->bufferFeatures |= unformatted;
         if (vk_format_has_depth(format) && (out->optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
            p->optimalTilingFeatures |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
      }
      if (ext->sType == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT) {
         VkDrmFormatModifierPropertiesListEXT *p = (void *)ext;
         if (!out->linearTilingFeatures) {
            p->drmFormatModifierCount = 0;
            continue;
         }
         if (!p->pDrmFormatModifierProperties) {
            p->drmFormatModifierCount = 1;
         } else if (p->drmFormatModifierCount) {
            p->pDrmFormatModifierProperties[0] = (VkDrmFormatModifierPropertiesEXT) {
               .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
               .drmFormatModifierPlaneCount = 1,
               .drmFormatModifierTilingFeatures = out->linearTilingFeatures,
            };
            p->drmFormatModifierCount = 1;
         }
      }
      if (ext->sType == VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT) {
         VkDrmFormatModifierPropertiesList2EXT *p = (void *)ext;
         if (!out->linearTilingFeatures) {
            p->drmFormatModifierCount = 0;
            continue;
         }
         if (!p->pDrmFormatModifierProperties) {
            p->drmFormatModifierCount = 1;
         } else if (p->drmFormatModifierCount) {
            p->pDrmFormatModifierProperties[0] = (VkDrmFormatModifierProperties2EXT) {
               .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
               .drmFormatModifierPlaneCount = 1,
               .drmFormatModifierTilingFeatures =
                  (VkFormatFeatureFlags2)out->linearTilingFeatures,
            };
            p->drmFormatModifierCount = 1;
         }
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceMemoryProperties(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties *pMemoryProperties)
{
   VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
   };
   loonggpu_GetPhysicalDeviceMemoryProperties2(physicalDevice, &props);
   *pMemoryProperties = props.memoryProperties;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceQueueFamilyProperties(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);

   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);
   vk_outarray_append_typed(VkQueueFamilyProperties, &out, props)
      *props = pdev->queue_family;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceImageFormatProperties(
   VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
   VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags,
   VkImageFormatProperties *pImageFormatProperties)
{
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
   };
   VkResult result = loonggpu_GetPhysicalDeviceImageFormatProperties2(
      physicalDevice,
      &(VkPhysicalDeviceImageFormatInfo2) {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .format = format,
         .type = type,
         .tiling = tiling,
         .usage = usage,
         .flags = flags,
      },
      &props);
   *pImageFormatProperties = props.imageFormatProperties;
   return result;
}

/* Both FD handle types share the underlying PRIME object. */
static VkExternalMemoryProperties
loonggpu_external_memory_properties(VkExternalMemoryHandleTypeFlags types)
{
   return (VkExternalMemoryProperties) {
      .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                                VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
      .exportFromImportedHandleTypes = types,
      .compatibleHandleTypes = types,
   };
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   VkPhysicalDeviceImageFormatInfo2 modifier_info = *pImageFormatInfo;
   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT) {
      const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *modifier =
         vk_find_struct_const(pImageFormatInfo->pNext,
                              PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT);
      if (!modifier || modifier->drmFormatModifier != DRM_FORMAT_MOD_LINEAR)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      modifier_info.tiling = VK_IMAGE_TILING_LINEAR;
      pImageFormatInfo = &modifier_info;
   }
   struct loonggpu_image_format_info info;
   const bool one_dimensional = pImageFormatInfo->type == VK_IMAGE_TYPE_1D;
   const bool volume = pImageFormatInfo->type == VK_IMAGE_TYPE_3D;
   const bool compressed = loonggpu_format_is_block_decoded(pImageFormatInfo->format);
   const VkImageUsageFlags2KHR usage =
      loonggpu_image_backing_usage(loonggpu_image_combined_usage(
         pImageFormatInfo->format, pImageFormatInfo->usage, pImageFormatInfo->pNext));
   const bool cube = pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
   VkImageFormatProperties *out = &pImageFormatProperties->imageFormatProperties;
   memset(out, 0, sizeof(*out));
   VK_FROM_HANDLE(loonggpu_physical_device, sparse_phys, physicalDevice);
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
       (!sparse_phys || !sparse_phys->sparse))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((pImageFormatInfo->flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT) &&
       (!sparse_phys || !sparse_phys->sparse || !sparse_phys->sparse->format(pImageFormatInfo->format, pImageFormatInfo->type,
                               VK_SAMPLE_COUNT_1_BIT, pImageFormatInfo->tiling, NULL)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkPhysicalDeviceExternalImageFormatInfo *external =
      vk_find_struct_const(pImageFormatInfo->pNext, PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO);
   VkExternalImageFormatProperties *external_props =
      vk_find_struct(pImageFormatProperties->pNext, EXTERNAL_IMAGE_FORMAT_PROPERTIES);
   if (external_props)
      external_props->externalMemoryProperties = (VkExternalMemoryProperties){0};
   if (loonggpu_multiplanar_format(pImageFormatInfo->format) ||
       loonggpu_plane_alias(pImageFormatInfo->format, pImageFormatInfo->flags)) {
      const VkImageFormatListCreateInfo *list =
         vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
      if (!loonggpu_multiplanar_usage(pImageFormatInfo->format, pImageFormatInfo->type,
                                      pImageFormatInfo->tiling, pImageFormatInfo->flags,
                                      usage, list) || (external && external->handleType))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      *out = (VkImageFormatProperties){
         .maxExtent = {4096, 4096, 1}, .maxMipLevels = 1,
         .maxArrayLayers = loonggpu_multiplanar_transfer_array(pImageFormatInfo->tiling, usage) ?
                           LOONGGPU_MAX_COLOR_ARRAY_LAYERS : 1,
         .sampleCounts = VK_SAMPLE_COUNT_1_BIT, .maxResourceSize = LOONGGPU_MAX_IMAGE_RESOURCE_SIZE,
      };
      VkSamplerYcbcrConversionImageFormatProperties *conversion =
         vk_find_struct(pImageFormatProperties->pNext, SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES);
      if (conversion)
         conversion->combinedImageSamplerDescriptorCount = vk_format_get_plane_count(pImageFormatInfo->format);
      return VK_SUCCESS;
   }
   if (compressed && (one_dimensional || pImageFormatInfo->tiling != VK_IMAGE_TILING_OPTIMAL ||
               (external && external->handleType)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if (loonggpu_format_uses_expanded_color(pImageFormatInfo->format) &&
       (pImageFormatInfo->tiling != VK_IMAGE_TILING_OPTIMAL ||
        (external && external->handleType)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   const VkExternalMemoryHandleTypeFlags fd_types =
      loonggpu_image_fd_types(pImageFormatInfo->format, pImageFormatInfo->tiling);
   if (external && (external->handleType & ~fd_types))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const bool depth = loonggpu_format_depth_info(pImageFormatInfo->format,
      &(uint8_t){0}, &(uint32_t){0});
   if (depth && pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR &&
       (one_dimensional || (usage & VK_IMAGE_USAGE_SAMPLED_BIT)))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   VkImageUsageFlags2KHR layout_usage;
   bool packed_color;
   VkFormat shadow_format;
   const VkImageFormatListCreateInfo *view_formats =
      vk_find_struct_const(pImageFormatInfo->pNext, IMAGE_FORMAT_LIST_CREATE_INFO);
   if (!loonggpu_image_usage_supported(pImageFormatInfo->format,
          pImageFormatInfo->type, pImageFormatInfo->tiling, pImageFormatInfo->flags,
          view_formats, usage, &layout_usage, &packed_color, &shadow_format) ||
       (shadow_format != VK_FORMAT_UNDEFINED && external && external->handleType))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   if ((pImageFormatInfo->tiling != VK_IMAGE_TILING_LINEAR &&
	pImageFormatInfo->tiling != VK_IMAGE_TILING_OPTIMAL) ||
       (pImageFormatInfo->type != VK_IMAGE_TYPE_2D && !one_dimensional && !volume) ||
       (volume && !loonggpu_color_volume_supported(pImageFormatInfo->format,
                     pImageFormatInfo->tiling, layout_usage)) ||
       (pImageFormatInfo->flags & ~LOONGGPU_IMAGE_CREATE_FLAGS) ||
       ((pImageFormatInfo->flags & LOONGGPU_IMAGE_3D_VIEW_FLAGS) && !volume) ||
       (cube &&
        !loonggpu_cube_compatible_supported(pImageFormatInfo->format, pImageFormatInfo->type,
           pImageFormatInfo->tiling, layout_usage)) ||
       (!compressed && !loonggpu_format_image_info(pImageFormatInfo->format, &info) &&
	!loonggpu_format_depth_info(pImageFormatInfo->format, &(uint8_t){ 0 },
				    &(uint32_t){ 0 })))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const uint32_t max_3d = LOONGGPU_MAX_IMAGE_DIMENSION_3D;
   out->maxExtent = volume ? (VkExtent3D){max_3d, max_3d, max_3d} :
      (VkExtent3D){4096, one_dimensional ? 1 : 4096, 1};
   const bool depth_mips = loonggpu_depth_mips_supported(pImageFormatInfo->format,
      pImageFormatInfo->type, pImageFormatInfo->tiling);
   out->maxMipLevels = (depth_mips || loonggpu_color_mips_supported(pImageFormatInfo->format,
      pImageFormatInfo->tiling, layout_usage)) ?
      (volume ? 1 + util_logbase2(max_3d) : LOONGGPU_MAX_IMAGE_MIP_LEVELS) : 1;
   out->maxArrayLayers = !volume && (depth_mips || loonggpu_color_arrays_supported(pImageFormatInfo->format,
      pImageFormatInfo->type, pImageFormatInfo->tiling, layout_usage)) ?
      LOONGGPU_MAX_COLOR_ARRAY_LAYERS : 1;
   out->sampleCounts = VK_SAMPLE_COUNT_1_BIT;
   if (!cube &&
       (loonggpu_color_msaa_supported(pImageFormatInfo->format, pImageFormatInfo->type,
                                      pImageFormatInfo->tiling, usage) ||
        loonggpu_depth_msaa_supported(pImageFormatInfo->format, pImageFormatInfo->type,
                                      pImageFormatInfo->tiling, usage)))
      out->sampleCounts |= VK_SAMPLE_COUNT_4_BIT;
   out->maxResourceSize = LOONGGPU_MAX_IMAGE_RESOURCE_SIZE;
   if (external_props && external && external->handleType)
      external_props->externalMemoryProperties = loonggpu_external_memory_properties(fd_types);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceSparseImageFormatProperties(
   VkPhysicalDevice physicalDevice, VkFormat format, VkImageType type,
   VkSampleCountFlagBits samples, VkImageUsageFlags usage,
   VkImageTiling tiling, uint32_t *pPropertyCount,
   VkSparseImageFormatProperties *pProperties)
{
   VkSparseImageFormatProperties sparse;
   VkImageFormatProperties props;
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   if (!pdev || !pdev->sparse || !pdev->sparse->format(format, type, samples, tiling, &sparse) ||
       loonggpu_GetPhysicalDeviceImageFormatProperties(physicalDevice, format, type, tiling,
          usage, VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT,
          &props) != VK_SUCCESS || !(props.sampleCounts & samples)) {
      *pPropertyCount = 0;
      return;
   }
   if (pProperties && !*pPropertyCount)
      return;
   if (pProperties)
      *pProperties = sparse;
   *pPropertyCount = 1;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount, VkSparseImageFormatProperties2 *pProperties)
{
   loonggpu_GetPhysicalDeviceSparseImageFormatProperties(physicalDevice, pFormatInfo->format,
      pFormatInfo->type, pFormatInfo->samples, pFormatInfo->usage, pFormatInfo->tiling,
      pPropertyCount, pProperties ? &pProperties->properties : NULL);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceToolProperties(
   VkPhysicalDevice physicalDevice, uint32_t *pToolCount,
   VkPhysicalDeviceToolProperties *pToolProperties)
{
   (void)physicalDevice;
   (void)pToolProperties;
   *pToolCount = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice, const VkPhysicalDeviceExternalBufferInfo *info,
   VkExternalBufferProperties *out)
{
   (void)physicalDevice;
   out->externalMemoryProperties = (VkExternalMemoryProperties) {
      .compatibleHandleTypes = info->handleType,
   };
   if (info->flags || !info->usage)
      return;
   if (info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT ||
       info->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      out->externalMemoryProperties = loonggpu_external_memory_properties(LOONGGPU_EXTERNAL_MEMORY_FD_TYPES);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(VkPhysicalDevice physicalDevice,
   uint32_t *pPropertyCount, VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(loonggpu_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out, pProperties, pPropertyCount);
   if (pdev->vk.supported_features.cooperativeMatrix) {
      static const unsigned sizes[] = {8, 32};
      static const VkComponentTypeKHR source_types[4][2] = {
         { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR },
         { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR },
         { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR },
         { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR },
      };
      for (unsigned shape = 0; shape < ARRAY_SIZE(sizes); ++shape) {
         for (unsigned i = 0; i < ARRAY_SIZE(source_types); ++i) {
            vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
               p->MSize = sizes[shape];
               p->NSize = sizes[shape];
               p->KSize = 16;
               p->AType = source_types[i][0];
               p->BType = source_types[i][1];
               p->CType = p->ResultType = i ? VK_COMPONENT_TYPE_UINT32_KHR : VK_COMPONENT_TYPE_SINT32_KHR;
               p->scope = VK_SCOPE_SUBGROUP_KHR;
               p->saturatingAccumulation = VK_FALSE;
            }
         }
      }
   }
   return vk_outarray_status(&out);
}
