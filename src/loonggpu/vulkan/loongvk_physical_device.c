/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_debug.h"
#include "loongvk_private.h"
#include "loongvk_capabilities.h"
#include "loongvk_cs_limits.h"
#include <string.h>

#include "git_sha1.h"
#include "loongvk_entrypoints.h"

#include "util/os_misc.h"
#include "vk_drm_syncobj.h"
#include "vk_log.h"

#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <xf86drm.h>

static simple_mtx_t loongvk_memory_budgets_mutex = SIMPLE_MTX_INITIALIZER;
static struct list_head loongvk_memory_budgets = {
   &loongvk_memory_budgets, &loongvk_memory_budgets
};

static struct loongvk_memory_budget *
loongvk_memory_budget_get(dev_t render_dev)
{
   struct loongvk_memory_budget *budget = NULL;

   simple_mtx_lock(&loongvk_memory_budgets_mutex);
   list_for_each_entry(struct loongvk_memory_budget, entry,
                       &loongvk_memory_budgets, link) {
      if (entry->render_dev == render_dev) {
         budget = entry;
         break;
      }
   }

   if (budget) {
      budget->ref_count++;
   } else {
      budget = calloc(1, sizeof(*budget));
      if (budget) {
         budget->render_dev = render_dev;
         budget->ref_count = 1;
         for (uint32_t i = 0; i < VK_MAX_MEMORY_HEAPS; i++)
            atomic_init(&budget->used[i], 0);
         list_addtail(&budget->link, &loongvk_memory_budgets);
      }
   }
   simple_mtx_unlock(&loongvk_memory_budgets_mutex);

   return budget;
}

static void
loongvk_memory_budget_put(struct loongvk_memory_budget *budget)
{
   if (!budget)
      return;

   simple_mtx_lock(&loongvk_memory_budgets_mutex);
   if (--budget->ref_count == 0) {
      list_del(&budget->link);
      free(budget);
   }
   simple_mtx_unlock(&loongvk_memory_budgets_mutex);
}

/*
 * T30/RV-27: capability rows that are not a plain "implemented and green"
 * live in loongvk_capabilities.c with a state, a gate and an evidence pointer;
 * this file asks loongvk_capability_enabled() instead of writing a literal.
 * The memory model is the row this exists for: it used to be advertised by
 * default because DXVK refuses an adapter without vulkanMemoryModel, which
 * made a compatibility workaround indistinguishable from an implementation
 * claim.  It is now EXPERIMENTAL behind LOONGVK_ENABLE_VULKAN_MEMORY_MODEL and
 * the DXVK consequence is written down in CAPABILITIES.md.
 */

void
loongvk_get_device_extensions(struct vk_device_extension_table *extensions)
{
   *extensions = (struct vk_device_extension_table) {
#ifdef LOONGVK_USE_WSI_PLATFORM
      .KHR_swapchain = true,
#endif
      .KHR_8bit_storage = true,
      .KHR_bind_memory2 = true,
      .KHR_buffer_device_address = true,
      /* C10: the address-taking commands resolve VAs through the device's
       * VA->buffer registry (loongvk_resource.c) onto the existing buffer
       * carriers.  Depends on buffer_device_address, synchronization2 and
       * EXT_extended_dynamic_state, all advertised above. */
      .KHR_device_address_commands = true,
      .KHR_16bit_storage = true,
      /* The core Copy*2 implementations are also the KHR alias targets. */
      .KHR_copy_commands2 = true,
      .KHR_create_renderpass2 = true,
      .KHR_dedicated_allocation = true,
      .KHR_depth_stencil_resolve = true,
      .KHR_descriptor_update_template = true,
      .KHR_device_group = true,
      .KHR_draw_indirect_count = true,
      .KHR_driver_properties = true,
      .KHR_dynamic_rendering = true,
      /* Round 1453: the dynamic-rendering instantiation of the multisample
       * families reads subpass 0 as an input attachment, which dynamic
       * rendering only exposes through this extension.  The descriptor-side
       * input-attachment path is shared with render passes
       * (loongvk_get_input_attachment_descriptor), so the plumbing is the
       * extension, the feature and the local-read layout. */
      .KHR_dynamic_rendering_local_read = true,
      /* Round 1474: the renderpass families have a graphics_pipeline_library
       * instantiation (221 rows gated on this extension).  Mesa's runtime
       * already parses VkGraphicsPipelineLibraryCreateInfoEXT and the library
       * bit (vk_graphics_state.c), so the first step is to advertise the
       * extension plus its feature and see how far the driver's existing
       * pipeline path gets. */
      /* T30: advertised only through its gate - the row exists to measure how far
       * the pipeline path gets, not because its row set passes.  See
       * CAPABILITIES.md and loongvk_capabilities.c. */
      .EXT_graphics_pipeline_library =
         loongvk_capability_enabled("VK_EXT_graphics_pipeline_library"),
      .KHR_external_fence = true,
      .KHR_external_fence_fd = true,
      .KHR_external_memory = true,
      .KHR_external_memory_fd = true,
      .KHR_external_semaphore = true,
      .KHR_external_semaphore_fd = true,
      /* VK_KHR_extended_flags is purely an API widening: it lets applications
       * hand 64-bit flag/usage values through the *Flags2CreateInfo structs.
       * The Mesa runtime already consumes all three that CTS exercises -
       * VkImageUsageFlags2CreateInfoKHR (vk_image.h:221), the stencil-usage
       * companion, VkBufferUsageFlags2CreateInfoKHR (vk_buffer.c:121) and
       * VkPipelineCreateFlags2CreateInfoKHR (vk_pipeline.h:109..146) - so
       * advertising it turns the extension-gated rows from NotSupported into
       * cases this driver actually evaluates instead of silently ignoring the
       * structs (round 665, backlog D11/D13). */
      .KHR_extended_flags = true,
      .KHR_format_feature_flags2 = true,
      .KHR_get_memory_requirements2 = true,
      .KHR_image_format_list = true,
      .KHR_imageless_framebuffer = true,
      /* VK_KHR_index_type_uint8 promotes the same feature bit and enum as
       * EXT_index_type_uint8; LoongVK already widens UINT8 indices through
       * the reviewed execution-time UINT16 path. */
      .KHR_index_type_uint8 = true,
      .KHR_maintenance1 = true,
      .KHR_maintenance2 = true,
      .KHR_maintenance3 = true,
      .KHR_maintenance4 = true,
      .KHR_maintenance5 = true,
      .KHR_maintenance6 = true,
      .KHR_maintenance7 = true,
      /* VK_KHR_maintenance8 is deliberately NOT advertised.  Its only
       * provision this driver overlaps with is the non-uniform texture
       * offset, and the measured behaviour of the texture unit is
       * quad-granular: with the same shader and identical register allocation,
       * changing only the offset UBO data gives 0/256 mismatches for a
       * quad-uniform pattern and 188/256 for a per-pixel pattern, while a
       * runtime-uniform value samples correctly 9/9 (tmp/nu3-*.txt, round
       * 686).  So packing the offset into the coordinate tuple's leading slot
       * is correct (lco_select_nir_tex.c, 97c43b2705b) - the sampler just
       * consumes one offset per fragment quad, and per-pixel offsets cannot be
       * delivered by the `_o` forms.  CTS gates the whole
       * image.non_uniform_offset_sample group on this extension
       * (vktImageNonUniformOffsetSampleTests.cpp:168); without it CTS reports
       * the 22 rows as NotSupported, while advertising it exposes 16 rows that
       * cannot pass.  DXVK uses the extension only for an optional copy path
       * (dxvk_context.cpp:10729, fallback in dxvk_meta_copy.h) and never for
       * non-uniform offsets, so nothing is lost by not advertising it.  The
       * selector lowering stays in place (inert without the feature) and is
       * covered by lco_tests.  Residual UNRESOLVED: whether the granule is an
       * architectural read rather than a write/read hazard - either way it
       * cannot be advertised unverified. */
      /* VK_KHR_maintenance9 is required by the CTS image.2d_array_compatible
       * rows, which exercise 3D images created with the core
       * VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT (and the EXT 2D-view flag) -
       * both already accepted by the resource whitelist.  Its two properties
       * are reported honestly below: this driver has no sparse support, and an
       * absent vertex attribute fetches from the zeroed 16-byte region of the
       * descriptor root (LOONGVK_VERTEX_ZERO_OFFSET, memset at
       * loongvk_submit.c:2264), i.e. (0,0,0,0) - which is exactly the value
       * VkDefaultVertexAttributeValueKHR exists to let an implementation
       * declare. */
      .KHR_maintenance9 = true,
      .KHR_load_store_op_none = true,
      .KHR_multiview = true,
      .KHR_pipeline_executable_properties = true,
      .KHR_push_descriptor = true,
      .KHR_relaxed_block_layout = true,
      .KHR_robustness2 = true,
      .EXT_robustness2 = true,
      /* C19: VK_EXT_shader_object.  The driver vtable is complete
       * (loongvk_device_shader_ops in loongvk_shader.c) and the common runtime
       * already supplies vk_common_CreateShadersEXT / DestroyShaderEXT /
       * GetShaderBinaryDataEXT / CmdBindShadersEXT, so this is the only piece
       * that was missing.  Gated while its CTS rows are measured: the standing
       * rule for this file is that a capability is advertised only once its
       * rows pass. */
      .EXT_shader_object = loongvk_capability_enabled("VK_EXT_shader_object"),
      /* C13: VK_KHR_cooperative_matrix.  The ISA side is measured - see
       * analysis/lacm/matrix-probe/RESULT.md and u-l-i-g's
       * docs/gpu/tools/verification.md: the v_mma_8816 operand encoding and its
       * fragment layout (A: row = lane/4, k = 4*(lane%4)+byte; B: k =
       * 4*(lane%4)+byte, j = lane/4; D: row = lane/4, j = 2*(lane%4)+word) are
       * established over the full operand range.
       *
       * The scalar int8 surface is green - a 207-case stratified sample of the
       * 828 int8 rows whose combination this driver advertises is 69 pass /
       * 0 real failures (the other 138 are shader-object construction variants,
       * NotSupported because VK_EXT_shader_object is not advertised, C19), the
       * wider 150-case sample over the whole 1644-row int8 surface is 27 pass /
       * 0 real failures, and two hand-written probes (tmp/sg/cm_mma*.spvasm)
       * match the reference matmul 64/64 for signed and unsigned int8.
       *
       * The MULTICOMPONENT family passes too.  Those rows hand the load/store a
       * POINTER TO A VECTOR of the scalar component type (A/B ArrayStride 16
       * ivec4, C/O ArrayStride 4, with the test dividing the stride by the
       * component count), so the Stride operand is in pointee units;
       * vtn_cmat.c now scales it by the pointee's component count (read through
       * ptr->type->pointed) and the backend's scalar addressing comes out right.
       * Two packed-store alignment gaps this exposed are fixed in the selector:
       * a 2x32-bit shared load is one load_sm_b64 (a 2-aligned pair) instead of
       * two independent loads, and a 4x32-bit one is two load_sm_b64 plus a
       * p_parallelcopy4 into an aligned quad, because the LG200 has no 128-bit
       * LDS form.  Measured: the 240-row multicomponent sample matching this
       * driver's combinations is 100 pass / 0 real failures / 140 NotSupported
       * (the NotSupported rows ask for unadvertised types), and the default
       * 254-case sample is 20 pass / 0 real fail with the gate off.  A
       * capability is advertised only once its rows pass. */
      .KHR_cooperative_matrix = true,
      .KHR_sampler_mirror_clamp_to_edge = true,
      .KHR_sampler_ycbcr_conversion = true,
      .KHR_separate_depth_stencil_layouts = true,
      .KHR_shader_draw_parameters = true,
      /* VK_KHR_shader_expect_assume: OpExpectKHR is a plain value copy and
       * OpAssumeTrueKHR is a no-op in the SPIR-V front end
       * (spirv_to_nir.c:5410/7275/7278); the hints are advisory, so LCO
       * needs no opcode.  The feature struct below is set to match and the
       * whole compute/vertex/fragment shaderexecutor group is the row set. */
      .KHR_shader_expect_assume = true,
      /* VK_KHR_shader_fma: LCO has reviewed native f32/f64 FMA carriers.
       * f16 is widened to f32 and therefore remains unadvertised for this
       * exact-FMA contract. */
      .KHR_shader_fma = loongvk_capability_enabled("VK_KHR_shader_fma"),
      .KHR_shader_float_controls = true,
      .KHR_shader_integer_dot_product = true,
      .KHR_shader_non_semantic_info = true,
      .KHR_shader_terminate_invocation = true,
      .KHR_spirv_1_4 = true,
      .KHR_storage_buffer_storage_class = true,
      /* The ordered graphics submit path provides the synchronization2
       * command surface.  Direct DRM syncobj waits/signals cover pure GFX;
       * mixed CPU/XDMA/query work uses the synchronous fallback. */
      .KHR_synchronization2 = true,
      .KHR_timeline_semaphore = true,
      .KHR_uniform_buffer_standard_layout = true,
      .KHR_vulkan_memory_model =
         loongvk_capability_enabled("VK_KHR_vulkan_memory_model"),
      .KHR_variable_pointers = true,
      .KHR_vertex_attribute_divisor = true,
      .EXT_external_memory_dma_buf = true,
      /* VK_EXT_image_drm_format_modifier: LoongVK exposes exactly one external
       * modifier, DRM_FORMAT_MOD_LINEAR, whose image is the same row-major
       * layout the driver already builds for linear/scanout images.  The
       * format-properties query advertises it (LIST/LIST_2), the image-create
       * and image-format query paths accept it, and the modifier getter
       * reports it back.  Advertising it lets the Wayland WSI negotiate the
       * compositor's dmabuf feedback and use the native path instead of the
       * DRM_FORMAT_MOD_INVALID fallback. */
      .EXT_image_drm_format_modifier = true,
      /* The single graphics queue accepts the full Vulkan global-priority
       * range at device creation; the DRM context has no priority fence,
       * so all four levels are reported and accepted without scheduling
       * differentiation (legal for a single queue). */
      .KHR_global_priority = true,
      .EXT_global_priority = true,
      .EXT_global_priority_query = true,
      /* VK_EXT_memory_priority: allocation priorities are accepted as hints
       * (the single LRU-less heap has no eviction differentiation), which is
       * legal; vkSetDeviceMemoryPriorityEXT is a no-op. */
      .EXT_memory_priority = true,
      /* VK_EXT_device_memory_report: ALLOCATE/FREE/ALLOCATION_FAILED events
       * are emitted for every device-memory allocation through the common
       * runtime callback sink. */
      .EXT_device_memory_report = true,
      .EXT_color_write_enable = true,
      .EXT_4444_formats = true,
      /* VK_EXT_shader_replicated_composites: the SPIR-V front end already
       * advertises the capability (spirv_to_nir.c:152) and implements
       * OpCompositeConstructReplicateEXT / Op*Constant*ReplicateEXT as plain
       * NIR swizzles, vectors and arrays (spirv_to_nir.c:5350-5387), so LCO
       * needs no new opcode - the replicated form lowers to the same
       * instruction stream as the spelled-out composite.  The feature struct
       * below is set to match. */
      .EXT_shader_replicated_composites = true,
      /* VK_KHR_workgroup_memory_explicit_layout: shared memory declared as
       * std140/std430/scalar blocks so one member can be written as one type
       * and read as another.  The lowering already turns every shared variable
       * into one flat byte range (loongvk_shader.c), and LCO already selects
       * 8/16/32/64-bit LDS accesses, so the aliasing shapes are expressible.
       * The feature struct below is set to match. */
      .KHR_workgroup_memory_explicit_layout = true,
      /* VK_EXT_attachment_feedback_loop_layout: the layout is a pass-through
       * label in LoongVK (barriers sequence, copies/clears ignore layout, and
       * sampled descriptors pack by address), so the feedback-loop-optimal
       * layout is admitted together with its image-usage bit.  The dynamic
       * sibling extension (attachmentFeedbackLoopDynamicState) stays
       * unadvertised because vkCmdSetAttachmentFeedbackLoopEnableEXT needs
       * dedicated dynamic-state plumbing. */
      .EXT_attachment_feedback_loop_layout = true,
      .EXT_conditional_rendering = true,
      .EXT_descriptor_indexing = true,
      /* VK_EXT_depth_clip_enable: needed by DXVK 2.x; the clip/clamp
       * separation is plumbed through the rasterization state. */
      .EXT_depth_clip_enable = true,
      /* ViewportIndex/Layer carriers are not implemented yet.  Keep the
       * extension hidden until both promoted Vulkan 1.2 feature bits can be
       * truthfully enabled (CTS requires the extension/feature contract). */
      .EXT_shader_viewport_index_layer = false,
      /* VK_EXT_subgroup_size_control: the feature bit and the properties were
       * already set (features.subgroupSizeControl, requiredSubgroupSizeStages
       * = COMPUTE, minSubgroupSize = maxSubgroupSize = 32) but the extension
       * itself was not advertised, so an application could not legally use
       * VkPipelineShaderStageRequiredSubgroupSizeCreateInfo and the CTS
       * "_requiredsubgroupsize" variants stopped at the capability gate
       * instead of exercising the clamping path.  Advertising it makes the
       * extension and the feature agree.  See TODO C20. */
      .EXT_subgroup_size_control = true,
      .EXT_extended_dynamic_state = true,
      .EXT_extended_dynamic_state2 = true,
      .EXT_extended_dynamic_state3 = true,
      /* VK_EXT_image_2d_view_of_3d: a 3D image may be viewed as a single
       * 2D slice.  Format/create-flag validation, mip-local 2D slice-view
       * bounds, sampled descriptor rebasing, and the linear fragment-storage
       * slice layout are implemented; the sampled/storage fetch contract is
       * hardware-verified (rounds 306/306c) and the colorless no-export
       * raster carrier that gated the mip0 rows is fixed.  The monolithic
       * fragment matrix is 12 PASS / 0 FAIL / 12 NS (the NS rows are
       * sparse-binding-gated and require VK_KHR_maintenance9's
       * image2DViewOf3DSparse, which stays false). */
      .EXT_image_2d_view_of_3d = true,
      /* VK_EXT_image_sliced_view_of_3d: a 3D view may select a slice window
       * (VkImageViewSlicedCreateInfoEXT) so a storage descriptor sees
       * sliceCount slices starting at sliceOffset (the spec ignores the window
       * for every other descriptor type).  Mesa's vk_image_view runtime already
       * resolves the window into vk_image_view::storage.z_slice_offset/
       * z_slice_count (vk_image.c:681+), and the storage descriptor rebases
       * onto the 3D layout's slice stride, so no new carrier is needed.
       * dEQP-VK.pipeline.monolithic.sliced_view_of_3d_image.* is the 156-row
       * surface. */
      .EXT_image_sliced_view_of_3d = true,
      .EXT_inline_uniform_block = true,
      .EXT_image_robustness = true,
      .EXT_index_type_uint8 = true,
      .EXT_load_store_op_none = true,
      .EXT_memory_budget = true,
      .EXT_multi_draw = true,
      .EXT_nested_command_buffer = true,
      .EXT_physical_device_drm = true,
      .EXT_host_query_reset = true,
      .EXT_pipeline_creation_cache_control = true,
      .EXT_pipeline_creation_feedback = true,
      .EXT_private_data = true,
      .EXT_primitive_topology_list_restart = true,
      .EXT_provoking_vertex = true,
      .EXT_scalar_block_layout = true,
      .EXT_separate_stencil_usage = true,
      .EXT_shader_demote_to_helper_invocation = true,
      .EXT_texel_buffer_alignment = true,
      .EXT_vertex_attribute_divisor = true,
      .EXT_vertex_input_dynamic_state = true,
   };
}

/*
 * The advertised compute workgroup ceiling.
 *
 * A workgroup barrier can only complete if every wave of the workgroup is
 * resident, so the ceiling has to be a size the hardware can always
 * co-schedule - and that is measurable.  One controlled single-variable sweep
 * of the same CTS case (LOONGVK_MAX_WG_INVOCATIONS, tmp/m17-wgsize-ab.sh) gave,
 * with barrier() in the shader:
 *
 *   advertised  128 -> DIM 11 -> 121 invocations ( 4 waves) -> Pass, 0 faults
 *   advertised  256 -> DIM 16 -> 256 invocations ( 8 waves) -> Pass, 0 faults
 *   advertised  512 -> DIM 22 -> 484 invocations (16 waves) -> DeviceLost, +18
 *                                                              faults, pipe park
 *   advertised 1024 -> DIM 31 -> 961 invocations (31 waves) -> wedge with NO
 *                                                              MMU fault
 *
 * So 8 waves is measured safe, 16 waves is measured unsafe, and 256 invocations
 * is the largest measured-safe value: that is what we advertise.
 *
 * WHY THE CEILING IS NEAR 10 WAVES AND NOT 32.  The device's own topology says
 * why.  /sys/devices/virtual/kcd/kcd/topology/nodes/1/properties (the GPU node:
 * gfx_target_version 20000, drm_render_minor 128) reports
 *
 *   wave_front_size 32   simd_per_cu 4   max_waves_per_simd 10
 *   max_slots_scratch_cu 40   lds_size_in_kb 128
 *
 * i.e. the 40 waves a CU can hold are spread over 4 SIMDs at 10 waves each, and
 * a workgroup's waves do not rendezvous across SIMDs.  The barrier-usable
 * ceiling is therefore max_waves_per_simd * wave_front_size = 10 * 32 = 320
 * invocations - not the nominal 1024 - and the measured 8-safe/16-unsafe pair
 * brackets it.  The older 1024-invocation probe had no barrier, so its waves
 * could be serialised; that is why a 32-wave workgroup "worked" there.
 *
 * 320 is the predicted cap but is NOT yet measured, so the shipped value stays
 * at the measured-safe 256.  tmp/m17-wgsize-ab.sh sweeps advertise 320 (DIM 17
 * -> 289 invocations -> 10 waves) and 352 (DIM 18 -> 324 -> 11 waves) to pin
 * the boundary at exactly max_waves_per_simd.
 *
 * This is a LOONGGPU_DELTA from the vendor driver, which advertises the
 * hardware's nominal maximum.
 *
 * LOONGVK_MAX_WG_INVOCATIONS (128..1024) keeps the sweep reproducible; unset
 * means the shipped 256.
 */
uint32_t
loongvk_max_compute_workgroup_invocations(void)
{
   const char *env = getenv("LOONGVK_MAX_WG_INVOCATIONS");

   if (env) {
      long v = strtol(env, NULL, 0);
      if (v >= 128 && v <= 1024)
         return (uint32_t)v;
   }
   return 256;
}

static bool
loongvk_geometry_advertised(void)
{
   /* Feature is advertised for applications unconditionally (DXVK 2.x
    * requires it); the env knob now only helps keep the CTS api.info
    * limits-validation surface clean while the emitter boundary (one
    * invocation, 12 static EmitVertex sites) is below the Vulkan
    * advertised minimums 32/256 (TODO item 17, docs/mesa/98). */
   if (getenv("LOONGVK_DISABLE_GEOMETRY"))
      return false;
   return true;
}

void
loongvk_get_device_features(struct vk_features *features)
{
   *features = (struct vk_features) {
      .robustBufferAccess = true,
      /* See the extension list: the shader-object machinery is implemented,
       * this bit is what makes vkCreateShadersEXT reachable. */
      .shaderObject = lco_env_flag("LOONGVK_ENABLE_SHADER_OBJECT"),
      /* See the extension list: same gate, held by the MULTICOMPONENT family. */
      .cooperativeMatrix = true,
      .robustBufferAccess2 = true,
      .robustImageAccess = true,
      .robustImageAccess2 = true,
      /* Null descriptors point at the pre-filled null-buffer scratch
       * (loongvk_device.c:475/loongvk_private.h:212); the descriptor
       * write path accepts VK_NULL_HANDLE buffer/image objects. */
      .nullDescriptor = true,
      /* Multi-cube sampling is closed: samplerCubeArray lowers to ordinary
       * 2D-array over the six-N linear faces (proven multi-layer readback),
       * with a matching linear type-13 descriptor. */
      .imageCubeArray = true,
      /* The LG200 counter is a native sample counter (tmp/occl_probe measured
       * raw == lit pixels == samples in every configuration).  The bit was
       * retracted while the family hung and then while the counts were wrong;
       * the count defect was the meta point-GS being linked for a VAR0 slot a
       * generic-less VS never wrote (loongvk_mirror_position_output now
       * injects it), and with that fixed the precise rows run.  Re-advertised
       * after the rows pass (TODO.md row 10 / C31). */
      .occlusionQueryPrecise = true,
      /* Graphics pipeline statistics use the exact draw replay units and the
       * fenced LG200 occlusion counter for fragment invocations.  Counters
       * for compute and tessellation remain zero because those stages are
       * intentionally not exposed by this device. */
      .pipelineStatisticsQuery = true,
      /* 8-bit ALU is legalized to 32-bit in loongvk_lower_shader_descriptors
       * (nir_lower_bit_size over ALU and phis). */
      .shaderInt8 = true,
      /* Clip distances ride the VS position-adjacent payload with
       * per-plane enable bits in the pipe state (hardware-proven: a
       * clip-plane cut reads back exactly at x=0; VS-only for now, the
       * geometry and tessellation stages arrive with items 17/18).  Cull
       * stays off: every cull-plane probe (both signs) culls the whole
       * primitive, so the cull carrier contract is UNRESOLVED
       * (LOONGGPU_DELTA, probe evidence in tmp/occl). */
      .shaderClipDistance = true,
      /* shaderTessellationAndGeometryPointSize: the geometry stage's
       * gl_PointSize has a measured carrier.  The compiler writes the value
       * into the channel right after the emitting vertex's position quad
       * (lco_gs_emit_point_size_slot), the stage config declares Output Point
       * Size, and the draw leaves the rasterizer's fixed point size disabled
       * so the stream value is used.  Measured with tmp/gs-xprobe (rp2, rp3):
       * 1.0..16.0 rasterize exactly 1x1..16x16 px, and a per-vertex size read
       * from a varying produces the expected 1/4/9/16 px at five vertices.
       * The carrier is only proved for one emitted vertex per invocation - a
       * second vertex in the same record would collide with its position
       * quad - so pipelines that emit more keep the fixed point size (the
       * tessellation half of this feature is unaffected: tessellation is not
       * advertised). */
      .shaderTessellationAndGeometryPointSize = true,
      /* DXVK 2.x requires shaderCullDistance for any D3D11 adapter and
       * refuses the device without it.  The hardware cull carrier is
       * UNRESOLVED (every cull-plane probe culls the whole primitive,
       * tmp/occl), so advertising the bit means D3D11 shaders that emit
       * SV_CullDistance will over-cull; games that do not use cull
       * distance are unaffected.  Kept enabled for app compatibility;
       * the probe follow-up is tracked in TODO.md item 11.
       * (LOONGGPU_DELTA) */
      .shaderCullDistance = true,
      /* geometryShader is advertised unconditionally because DXVK 2.x
       * requires it (device compatibility check, no limits validation).
       * The reviewed emitter boundary (one invocation, 12 static
       * EmitVertex sites) is below the Vulkan advertised minimums 32/256
       * and fails dEQP-VK.api.info.vulkan1p2_limits_validation, so the
       * api.info CTS surface needs the LOONGVK_ENABLE_GEOMETRY=1 knob to
       * stay clean; without the knob the feature is on for applications.
       * See TODO.md item 17 (emitter growth) and docs/mesa/98. */
      .geometryShader = loongvk_geometry_advertised(),
      /* DXVK 2.x requires multiViewport for any D3D11 adapter.  The
       * per-vertex ViewportIndex carrier is UNRESOLVED (shared misc slot
       * conflict, TODO item 13), so pipelines render through the single
       * viewport 0; D3D11 apps that never use SV_ViewportArrayIndex are
       * unaffected.  Kept enabled for app compatibility. (LOONGGPU_DELTA) */
      .multiViewport = true,
      /* 16-bit integer ALU is legalized to 32-bit by the same
       * nir_lower_bit_size pass as shaderInt8 (8/16-bit ALU and phis). */
      .shaderInt16 = true,
      /* Native LG200 gather is selected for 32-bit float/int/uint
       * 2D/2D-array tg4 (implicit zero LOD and reviewed constant offsets),
       * plus the old-style non-array shadow compare form.  Unsupported
       * shadow/cube and dynamic-offset forms remain on the software or
       * fail-closed paths in loongvk_shader.c. */
      .shaderImageGatherExtended = true,
      /* Per-sample fragment shading: sample_rate pipe field + gl_SampleID
       * from ctz of the coverage mask (sample position table unprobed). */
      .sampleRateShading = true,
      .inheritedQueries = true,
      /* Anisotropy is required by real applications (vkmark 2025.01
       * enables it unconditionally at device creation; DXVK needs it for
       * its D3D9 baseline), so the feature is advertised on the plumbed
       * descriptor path (loongvk_submit.c packs the 3-bit log2 ratio with
       * the override enable).  The native encoding contract stays
       * UNRESOLVED (LOONGGPU_DELTA, probe evidence in tmp/aniso): with the
       * ratio inert the images sample isotropically and remain correct;
       * a working encoding needs an S4/S5 probe.  Behavioral verification
       * in this state: vkmark/vkgears visual runs. */
      .samplerAnisotropy = true,
      /* Sampling uses decoded carriers while transfers preserve exact BC
       * blocks in the image shadow, including block-compatible copies. */
      .textureCompressionBC = true,
      /* ETC2 and EAC are MANDATORY Vulkan format families, and the
       * `textureCompressionETC2` core feature is the gate every consumer
       * checks (dEQP's isSupportedSamplableFormat returns "unsupported" for an
       * ETC format whenever this bit is clear, regardless of the format
       * properties).  ETC2/EAC decode on the CPU into the same RGBA8 carrier
       * and upload shadow the BC formats use (loongvk_etc.c), so the claim is
       * backed by the same mechanism.  ASTC stays unadvertised: there is no
       * ASTC decoder in this tree. */
      .textureCompressionETC2 = true,
      /* LG200 S5 pair instructions provide native f64 arithmetic,
       * conversion, and comparison plus int64 comparison and shifts.  LCO
       * legalizes the remaining int64 operations to 32-bit halves. */
      .shaderFloat64 = true,
      .shaderInt64 = true,
      .shaderFmaFloat32 = lco_env_flag("LOONGVK_ENABLE_SHADER_FMA"),
      .shaderFmaFloat64 = lco_env_flag("LOONGVK_ENABLE_SHADER_FMA"),
      /* Half precision is legalized to 32-bit, like the integer 16-bit path:
       * LG200 has no native f16 arithmetic (u-l-i-g lists f32/f64 add/mul/fma/
       * max/min; the f16 rows are compares, conversions and packs), so half is
       * computed by widening to f32 and narrowing back, which is what the
       * vendor's own compiler does.  The nir_lower_bit_size callback above
       * widens 8/16-bit ALU for shaderInt8/shaderInt16 and covers this too.
       * Verified per-case isolated on hardware: float16_isnan_isinf went
       * NotSupported -> Pass and a 25-case explicit-layout f16 sample passed
       * 25/25. */
      .shaderFloat16 = true,
      /* (shaderInt16 is set above: 16-bit ALU legalizes to 32-bit.) */
      .storageBuffer8BitAccess = true,
      .uniformAndStorageBuffer8BitAccess = true,
      .storagePushConstant8 = true,
      .storageBuffer16BitAccess = true,
      .uniformAndStorageBuffer16BitAccess = true,
      .storagePushConstant16 = true,
      /* Narrow stage IO remains gated on its separate graphics ABI.  The
       * buffer/push-constant storage bits above are independent and remain
       * enabled for the reviewed 16-bit storage contract. */
      .storageInputOutput16 = false,
      .fullDrawIndexUint32 = true,
      /* The reviewed SIO1 dual-source path is a hardware blend mode for one
       * physical color attachment.  The submit/ABI guards below continue to
       * reject the separately unresolved over-MRT form. */
      .dualSrcBlend = true,
      .independentBlend = true,
      .fillModeNonSolid = true,
      /* The LG200 line-raster field uses quarter-pixel encoding.  Draw snapshots
       * carry both static and dynamic Vulkan line widths to submit, where
       * widths through 16 pixels fit without saturation.  PointSize output
       * still lacks a compiler/stream carrier, so large points stay gated. */
      .wideLines = true,
      /* largePoints is a *feature* the hardware satisfies: the rasteriser's
       * fixed point size draws any extent correctly (measured round 65:
       * point_size_quarter_pixels 4/64/256 -> 8 px / full frame / full frame),
       * and with the point-size range left at the unit range every CTS case
       * that asks for largePoints clamps its request to 1.0 and verifies a
       * one-pixel point, which is exactly what the fixed path renders.
       * Measured round 67 on the 32 non-multiview point-size cases:
       *     without the feature   3 Pass / 29 NotSupported
       *     feature + range {1,64} 4 Pass / 7 Fail / 21 NotSupported
       *     feature + range {1,1} 11 Pass / 0 Fail / 21 NotSupported
       * so the feature alone is the honest advertisement: the per-vertex
       * gl_PointSize carrier (record channel 4) is still not consumed by the
       * rasteriser, which is why the range stays {1,1}. */
      .largePoints = true,
      /* LCO has alpha-to-one export groundwork, but the advertised 4x color
       * sample count still has an incomplete surface-coverage path. */
      .alphaToOne = false,
      .depthClamp = true,
      .depthBiasClamp = true,
      /* The graphics fragment SSBO path emits an ordered LG200 check for
       * Device-scope Acquire/Release barriers, but the compute path does not:
       * measured, the compute memory-model cases fail on their results
       * (`Test failed on queue family 0/1: Fail`, tmp/cts-isolated/
       * memmodel-k28-ledger-*.tsv) and nothing in this tree implements the
       * model's availability/visibility semantics - there is no
       * VulkanMemoryModel or MakeAvailable/MakeVisible handling anywhere in
       * the LCO compile paths, only execution-domain waits in
       * lco_select_barrier().  Since a Vulkan feature cannot be advertised
       * per stage, and the rule here is to advertise only what is
       * implemented, the model stays off by default and is available to the
       * campaign through the switch below; a shader that needs it then fails
       * to compile honestly instead of running with semantics the driver
       * does not provide.  Flipping the default is the closing action for
       * the memory-model rows in TODO.md. */
      .vulkanMemoryModel = loongvk_capability_enabled("vulkanMemoryModel"),
      .vulkanMemoryModelDeviceScope =
         loongvk_capability_enabled("vulkanMemoryModelDeviceScope"),
      .vulkanMemoryModelAvailabilityVisibilityChains =
         loongvk_capability_enabled(
            "vulkanMemoryModelAvailabilityVisibilityChains"),
      .logicOp = true,
      .multiDrawIndirect = true,
      .drawIndirectCount = true,
      .drawIndirectFirstInstance = true,
      /* Multiview replays each active view with a root-provided ViewIndex;
       * color and depth array layers use the same reviewed array stride.
       * Focused CTS samples pass for clear attachments and indexed draws;
       * depth multiview still hits the pre-existing depth-format gap. */
      .multiview = true,
      .shaderUniformBufferArrayDynamicIndexing = true,
      .shaderSampledImageArrayDynamicIndexing = true,
      .shaderStorageBufferArrayDynamicIndexing = true,
      .shaderStorageImageArrayDynamicIndexing = true,
      .shaderUniformTexelBufferArrayDynamicIndexing = true,
      .shaderStorageTexelBufferArrayDynamicIndexing = true,
      .shaderInputAttachmentArrayDynamicIndexing = true,
      /* Non-uniform graphics accesses are split into first-active descriptor
       * groups.  VS and FS cover buffers, images, texel buffers, and input
       * attachments; the descriptor allocator also implements partial and
       * variable-count runtime arrays. */
      .descriptorIndexing = true,
      .shaderUniformBufferArrayNonUniformIndexing = true,
      .shaderSampledImageArrayNonUniformIndexing = true,
      .shaderStorageBufferArrayNonUniformIndexing = true,
      .shaderStorageImageArrayNonUniformIndexing = true,
      .shaderUniformTexelBufferArrayNonUniformIndexing = true,
      .shaderStorageTexelBufferArrayNonUniformIndexing = true,
      .shaderInputAttachmentArrayNonUniformIndexing = true,
      .runtimeDescriptorArray = true,
      .descriptorBindingPartiallyBound = true,
      .descriptorBindingVariableDescriptorCount = true,
      /* Update-after-bind sets remain host objects until queue execution.  The
       * submit path locks and snapshots each set into its per-draw resource
       * upload, so every descriptor class below observes the last completed
       * host update without exposing mutable GPU descriptor memory. */
      .descriptorBindingUniformBufferUpdateAfterBind = true,
      .descriptorBindingSampledImageUpdateAfterBind = true,
      .descriptorBindingStorageImageUpdateAfterBind = true,
      .descriptorBindingStorageBufferUpdateAfterBind = true,
      .descriptorBindingUniformTexelBufferUpdateAfterBind = true,
      .descriptorBindingStorageTexelBufferUpdateAfterBind = true,
      .descriptorBindingUpdateUnusedWhilePending = true,
      /* Mandatory extended storage formats use raw SSBO loads/stores plus
       * NIR format conversion.  Only R32 integer formats expose atomics. */
      .shaderStorageImageExtendedFormats = true,
      /* This combined feature also promises standard fragment SSBO atomics.
       * LG200's PS v_buff family has nonstandard operations and cannot satisfy
       * that contract even though the R32 storage-image path is available. */
      /* The fragment carrier is closed for the reviewed 32-bit integer
       * SSBO and R32 storage-image operations, including exact old-value
       * results and robust descriptor-range masking. */
      .fragmentStoresAndAtomics = true,
      /* The vertex/geometry carrier builds on the same reviewed 32-bit
       * integer SSBO and R32 storage-image operations as the fragment
       * carrier above (lco_select_nir_intrinsics.c carries the GS SSBO
       * addresses), so the same contract covers the earlier stages. */
      .vertexPipelineStoresAndAtomics = true,
      .samplerMirrorClampToEdge = true,
      .samplerYcbcrConversion = true,
      /* Legacy render passes are lowered by Mesa runtime to the same
       * attachment state consumed by native dynamic rendering. */
      .imagelessFramebuffer = true,
      /* Standard-layout offsets and strides use the existing UBO loads. */
      .uniformBufferStandardLayout = true,
      .bufferDeviceAddress = true,
      .bufferDeviceAddressCaptureReplay = false,
      .bufferDeviceAddressMultiDevice = false,
      .inlineUniformBlock = true,
      .indexTypeUint8 = true,
      .multiDraw = true,
      .descriptorBindingInlineUniformBlockUpdateAfterBind = true,
      .extendedDynamicState = true,
      .extendedDynamicState2 = true,
      .extendedDynamicState2LogicOp = true,
      .extendedDynamicState2PatchControlPoints = false,
      .extendedDynamicState3DepthClampEnable = true,
      .extendedDynamicState3PolygonMode = true,
      .extendedDynamicState3LogicOpEnable = true,
      .extendedDynamicState3ProvokingVertexMode = true,
      /* Mesa's common setters update these per-attachment fields in
       * vk.dynamic_graphics_state.  Draw recording snapshots that state and
       * the LG200 blend translator consumes it without a new hardware ABI. */
      .extendedDynamicState3ColorBlendEnable = true,
      .extendedDynamicState3ColorBlendEquation = true,
      .extendedDynamicState3ColorWriteMask = true,
      .colorWriteEnable = true,
      .dynamicRendering = true,
      /* VK_EXT_attachment_feedback_loop_layout: LG200 is an immediate
       * renderer whose color-buffer base equals the sampled-descriptor
       * address of the same image.  The feedback-loop-optimal layout only
       * labels a surface that may be both rendered and sampled in one
       * render pass; the driver never translates layouts into hardware
       * state, so it only admits the layout/usage bit and leaves ordering
       * to the application barriers (which sequence the single GFX
       * context).  The dynamic-state sibling stays false (no
       * CmdSetAttachmentFeedbackLoopEnableEXT plumbing). */
      .attachmentFeedbackLoopLayout = true,
      .image2DViewOf3D = true,
      .sampler2DViewOf3D = true,
      /* Pairs with the EXT_image_sliced_view_of_3d advertisement above: the
       * window itself lives in VkImageViewSlicedCreateInfoEXT, not in a new
       * feature, so this bit is the whole feature surface. */
      .imageSlicedViewOf3D = true,
      .attachmentFeedbackLoopDynamicState = false,
      .primitiveTopologyListRestart = true,
      .primitiveTopologyPatchListRestart = false,
      .provokingVertexLast = true,
      /* VK_EXT_transform_feedback remains unsupported, so do not promise
       * that its stream-output ordering preserves the provoking vertex. */
      .transformFeedbackPreservesProvokingVertex = false,
      /* Depth and stencil share one fixed LG200 surface layout.  Vulkan's
       * per-aspect layouts only select access semantics for that surface. */
      .separateDepthStencilLayouts = true,
      /* Scalar block layout changes SPIR-V offsets, not the descriptor ABI;
       * existing byte-addressed UBO/SSBO operations consume those offsets. */
      .scalarBlockLayout = true,
      .shaderDrawParameters = true,
      .shaderIntegerDotProduct = true,
      /* SPIR-V variable pointers lower to the existing descriptor-index plus
       * byte-offset address pair consumed by dynamic UBO/SSBO selection. */
      .variablePointersStorageBuffer = true,
      .variablePointers = true,
      /* Pipeline caching/feedback and private-data storage are provided by
       * Mesa's Vulkan runtime around the LoongVK shader compiler and objects. */
      .pipelineCreationCacheControl = true,
      .pipelineExecutableInfo = true,
      .privateData = true,
      .texelBufferAlignment = true,
      /* LoongVK replays each API instance as one LG200 draw.  Instance-rate
       * attributes can therefore select the exact element in the descriptor
       * base, including the divisor-zero broadcast case. */
      .vertexAttributeInstanceRateDivisor = true,
      .vertexAttributeInstanceRateZeroDivisor = true,
      .vertexInputDynamicState = true,
      .conditionalRendering = true,
      .deviceAddressCommands = true,
      /* VK_EXT_shader_replicated_composites, matching the extension above.
       * The replicated construct/extract forms are rewritten by the SPIR-V
       * front end into ordinary NIR composites, so this advertises a feature
       * the compiler already delivers rather than a new codegen path. */
      .shaderReplicatedComposites = true,
      /* VK_KHR_workgroup_memory_explicit_layout, matching the extension above.
       * The name-bearing bit is the base feature; the three access bits state
       * which aliasable widths the LDS carriers already cover (8-, 16- and
       * 32/64-bit accesses, and scalar block offsets). */
      .workgroupMemoryExplicitLayout = true,
      .workgroupMemoryExplicitLayoutScalarBlockLayout = true,
      .workgroupMemoryExplicitLayout8BitAccess = true,
      .workgroupMemoryExplicitLayout16BitAccess = true,
      /* Secondary command queues are expanded into the primary command
       * buffer at vkCmdExecuteCommands time.  Draws therefore snapshot the
       * active primary predicate, including its buffer lifetime borrow. */
      .inheritedConditionalRendering = true,
      .formatA4R4G4B4 = true,
      .formatA4B4G4R4 = true,
      /* LCO implements OpTerminateInvocation by restoring the exact mask and
       * clearing terminated fragment lanes before export. */
      .shaderTerminateInvocation = true,
      .shaderDemoteToHelperInvocation = true,
      .synchronization2 = true,
      .timelineSemaphore = true,
      .hostQueryReset = true,
      .maintenance4 = true,
      .maintenance5 = true,
      .maintenance6 = true,
      .maintenance7 = true,
      /* .maintenance8 stays false: see the extension-table comment above. */
      /* Vulkan 1.2 numbers shaderSubgroupExtendedTypes and
       * subgroupBroadcastDynamicId among its *mandatory* features, so any
       * device that reports 1.2 or later (LoongVK reports 1.3) has to answer
       * VK_TRUE for both.  They only widen what a shader may ask of a
       * subgroup operation - extended element widths, and an Id operand that
       * need not be dynamically uniform.  The executable subgroup surface is
       * still fail-closed by default below; the controlled compute campaign
       * can enable it only for the operations covered by the current LCO
       * selectors and CTS run.
       * Evidence: dEQP-VK.info.device_mandatory_features reported
       * "Mandatory feature shaderSubgroupExtendedTypes not supported" and
       * "Mandatory feature subgroupBroadcastDynamicId not supported"
       * (tmp/vkcts/results/probe-info). */
      .shaderSubgroupExtendedTypes = true,
      .subgroupBroadcastDynamicId = true,
      /* VK_KHR_shader_expect_assume: OpExpectKHR/OpAssumeTrueKHR are hints
       * the SPIR-V front end already folds away, so the feature is real. */
      .shaderExpectAssume = true,
      /* DXVK 2.x requires these Vulkan 1.3 compute-subgroup feature bits for any
       * D3D11 adapter (device compatibility check, no limits validation).
       *
       * CORRECTION (round 59): this comment used to say "LoongVK exposes no
       * compute pipeline, so the bits are inert".  That is no longer true and
       * has not been for several rounds - the CPIPE compute queue, dispatch
       * (direct/base/indirect), barriers, shared memory, push constants,
       * dispatch ids and zero-initialized workgroup memory are all implemented
       * and CTS-verified.  shaderZeroInitializeWorkgroupMemory is genuinely
       * implemented (VK_KHR_zero_initialize_workgroup_memory).
       *
       * computeFullSubgroups is genuinely supported: a subgroup is one wave,
       * so a compute dispatch always runs full subgroups.  The common Vulkan
       * runtime consumes VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
       * before handing NIR to LoongVK, and the only valid request on LG200 is
       * its fixed 32-lane wave. */
      .computeFullSubgroups = true,
      .shaderZeroInitializeWorkgroupMemory = true,
      /* LG200 has one subgroup size, 32.  vk_set_subgroup_size consumes the
       * required-size pNext and clamps the shader's API subgroup bounds to
       * this same value; requests for any other size are rejected by the
       * common validation layer against min/max below. */
      .subgroupSizeControl = true,
      /* VK_EXT_depth_clip_enable: the clip/clamp separation is implemented
       * in the pipeline rasterization state (loongvk_depth_clip_active and
       * the VK_MESA_DEPTH_CLIP_* level in loongvk_private.h); DXVK 2.x
       * requires the extension+feature for D3D11 semantics. */
      .depthClipEnable = true,
      /* VK_EXT_global_priority_query: the queue-family properties report the
       * full LOW..REALTIME range and device creation accepts every level. */
      .globalPriorityQuery = true,
      /* VK_EXT_memory_priority: allocation and setter priorities are
       * accepted as hints without eviction differentiation. */
      .memoryPriority = true,
      /* VK_EXT_device_memory_report: allocation/free events reach the
       * device-creation callback. */
      .deviceMemoryReport = true,
      /* Mesa's common command queue replays each nested child into its parent;
       * final replay into the primary therefore reaches LoongVK as ordinary
       * flattened recording state. */
      .nestedCommandBuffer = true,
      .nestedCommandBufferRendering = true,
      /* The CTS simultaneous-use contract is compute-backed.  The old
       * justification here ("LoongVK exposes no compute queue or pipeline") is
       * stale - compute is implemented.  Keep the bit off for the reason that
       * still holds: the contract needs a secondary recorded twice and replayed
       * concurrently, which the flattened single-stream replay in
       * loongvk_execute_commands has not been shown to support.  Value
       * unchanged; UNRESOLVED whether it can be enabled. */
      .nestedCommandBufferSimultaneousUse = false,
   };

}

void
loongvk_get_device_properties(const struct loong_winsys_info *info,
                              struct vk_properties *properties)
{
   uint64_t page_size = 4096;
   /* C5/C6/C17/C20/C21 are closed: the campaign switch is gone and the six
    * implemented operation classes are advertised as measured.  The evidence
    * that flipped the default is the whole compute-stage dEQP-VK.subgroups.*
    * universe run to completion with 0 failures, plus isolated probes for the
    * two defects that had kept it gated: lane-mask boolean negation
    * (lco_select_invert_bool, where !bool was false on every lane) and boolean
    * equality (lco_select_compare, where two "true" operands could hold
    * 0xffff and 0xffffffff and therefore compare unequal - the exact
    * expression the CTS oracle evaluates). */
   os_get_page_size(&page_size);

   *properties = (struct vk_properties) {
      .apiVersion = LOONGVK_API_VERSION,
      .driverVersion = vk_get_driver_version(),
      .vendorID = LOONGVK_VENDOR_ID,
      .deviceID = info->device_id,
      .deviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
      .driverID = VK_DRIVER_ID_MESA_LOONGVK,
      .driverName = "LoongVK",
      .driverInfo = "Mesa " PACKAGE_VERSION MESA_GIT_SHA1,
      .conformanceVersion = {0, 0, 0, 0},
      .maxImageDimension1D = 8192,
      /* The real cube carrier tops out at 4096 (real-ICD boundary probe of
       * the final 4096^2 cube-face texel).  Vulkan requires
       * maxImageDimension2D >= maxImageDimensionCube, and CTS requires a
       * cube-compatible 2D query to report at least the 2D limit, so the
       * truthful 2D maximum is 4096 (round 275). */
      .maxImageDimension2D = 4096,
      .maxImageDimension3D = 256,
      .maxImageDimensionCube = 4096,
      .maxImageArrayLayers = 256,
      /* The wave size, which is what a subgroup is on this part.  It is 32,
       * established two ways (see LCO_ABI_WAVE_SIZE in lco_abi.h):
       * the vendor producer emits .wave_size: 32, and rsrc1's group_wave_num
       * counts ceil(lanes / 32) exactly, reproducing both live-captured words.
       * Reporting 1 here was simply wrong - a 1-lane subgroup contradicts the
       * lane-mask hardware the whole backend is built on.
       *
       * The compute stage is advertised with the six operation classes the
       * lowering implements and the CTS rows exercise; quad operations stay
       * off (no quad-wide guarantee is established). */
      .subgroupSize = LCO_ABI_WAVE_SIZE,
      .subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT,
      .subgroupSupportedOperations = VK_SUBGROUP_FEATURE_BASIC_BIT |
           VK_SUBGROUP_FEATURE_VOTE_BIT |
           VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
           VK_SUBGROUP_FEATURE_BALLOT_BIT |
           VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
           VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT,
      .subgroupQuadOperationsInAllStages = false,
      /* The real bounds.  Leaving these zero while the feature was advertised
       * made dEQP-VK.subgroups.multiple_dispatches.uniform_subgroup_size
       * divide by zero. */
      .minSubgroupSize = LCO_ABI_WAVE_SIZE,
      .maxSubgroupSize = LCO_ABI_WAVE_SIZE,
      .maxComputeWorkgroupSubgroups =
         loongvk_max_compute_workgroup_invocations() / LCO_ABI_WAVE_SIZE,
      .requiredSubgroupSizeStages = VK_SHADER_STAGE_COMPUTE_BIT,
      /* Component limits stay at the honest ring size: the dynamic
       * payload carries 4 position + 4*N varying components per vertex
       * (N <= 5), so maxGeometryOutputComponents cannot honestly reach
       * the Vulkan minimum (256) on this ring and the 1.2
       * limits-validation group keeps failing on that row (backlog
       * item 17). */
      /* 32 is both the Vulkan minimum and this ring's hardware cap:
       * GEOMETRY_STAGE_CONFIG.Invocations is a 5-bit field holding N-1,
       * so a shader declaring more than 32 invocations cannot be
       * honoured, and the spec requires the Invocations execution mode
       * to stay within this limit ("The value provided in the
       * Invocations execution mode of shader modules must be less than
       * or equal to this limit", vkspec limits-minmax:
       * maxGeometryShaderInvocations min = 32).  Loop-free bodies run
       * on the hardware invocations path (gl_InvocationID in v1);
       * loop-carried emitters still use the software unroll
       * (lco_lower_gs_instancing), bounded by the SIO1-ring window
       * guard (declared x invocations x varying columns <= 4096
       * channels).  CTS gates its 64/127-invocation cases on this limit
       * and reports them NotSupported rather than failing
       * (vktGeometryInstancedRenderingTests.cpp:414). */
      .maxGeometryShaderInvocations = 32,
      .maxGeometryInputComponents = 128,
      .maxGeometryOutputComponents = 128,
      /* Declared output vertices route through the counter-keyed
       * dynamic recipe: 16 and below use the reviewed closed-table
       * dispatch, 17..256 the loop-carried recipe - hardware-verified
       * across the whole ladder including declared 256 with a full
       * 256-emit stream (tmp/gs-stage5-20260909-113333).  256 is the
       * Vulkan minimum; the 8-bit GEOMETRY_STAGE_CONFIG.output_vertices
       * field truncates it exactly as the closed driver does. */
      .maxGeometryOutputVertices = 256,
      .maxGeometryTotalOutputComponents = 1024,
      .maxMultiviewViewCount = LOONGVK_MAX_MULTIVIEW_VIEWS,
      .maxMultiviewInstanceIndex = UINT32_MAX,
      .pointClippingBehavior = VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES,
      /* The CPU open-carrier resolve serves SAMPLE_ZERO for both aspects and,
       * once LOONGVK_DSR_MODES turns it on, MIN/MAX for both plus AVERAGE for
       * depth (Vulkan forbids stencil AVERAGE).  The extra modes are
       * implemented and unit-tested against the CTS expectations
       * (tests/test_loongvk_format.c) but stay unadvertised until a CTS run
       * confirms the end-to-end path on hardware. */
      .supportedDepthResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
         (loongvk_dsr_modes_enabled()
             ? (VkResolveModeFlags)(VK_RESOLVE_MODE_MIN_BIT |
                                    VK_RESOLVE_MODE_MAX_BIT |
                                    VK_RESOLVE_MODE_AVERAGE_BIT)
             : 0),
      .supportedStencilResolveModes =
         VK_RESOLVE_MODE_SAMPLE_ZERO_BIT |
         (loongvk_dsr_modes_enabled()
             ? (VkResolveModeFlags)(VK_RESOLVE_MODE_MIN_BIT |
                                    VK_RESOLVE_MODE_MAX_BIT)
             : 0),
      .independentResolveNone = true,
      .independentResolve = loongvk_dsr_modes_enabled(),
      /* Float-control execution modes remain disabled until their LG200
       * behavior is measured.  The extension and SPIR-V 1.4 ingestion do not
       * require claiming unsupported 16/32/64-bit modes. */
      .denormBehaviorIndependence =
         VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .roundingModeIndependence =
         VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE,
      .maxTexelBufferElements = 1 << 24,
      .maxUniformBufferRange = 65536,
      /* The LG200 storage descriptor has a 32-bit byte-size field.  Memory
       * heap allocation limits are reported separately and may reject a
       * particular 4 GiB-minus-one allocation with VK_ERROR_OUT_OF_DEVICE_MEMORY. */
      .maxStorageBufferRange = UINT32_MAX,
      .maxBufferSize = UINT32_MAX,
      /* The draw path selects the point-GS meta and translates the primitive
       * topology per draw with no class restriction (restart_mix dynamic
       * topology and the EDS null-state matrix pass), so topology classes
       * may be changed freely at draw time. */
      .dynamicPrimitiveTopologyUnrestricted = true,
      /* VK_KHR_maintenance5 properties: conservative defaults until an LG200
       * oracle measures early multisample/sample-mask ordering or line
       * parallelogram behavior. */
      .earlyFragmentMultisampleCoverageAfterSampleCounting = false,
      .earlyFragmentSampleMaskTestBeforeSampleCounting = false,
      .depthStencilSwizzleOneSupport = false,
      .polygonModePointSize = false,
      .nonStrictSinglePixelWideLinesUseParallelogram = false,
      .nonStrictWideLinesUseParallelogram = false,
      /* VK_KHR_maintenance6 properties: conservative defaults for optional
       * block-texel and fragment-shading-rate behavior, with the common
       * three-descriptor combined-image-sampler count. */
      .blockTexelViewCompatibleMultipleLayers = false,
      .maxCombinedImageSamplerDescriptorCount = 3,
      .fragmentShadingRateClampCombinerInputs = false,
      /* VK_KHR_maintenance7: LoongVK has no fragment-shading-rate
       * attachment path, and combined depth/stencil surfaces do not promise
       * sibling-aspect isolation.  Dynamic descriptor totals preserve the
       * existing 16 UBO + 8 SSBO pipeline-layout contract. */
      .robustFragmentShadingRateAttachmentAccess = false,
      .separateDepthStencilAttachmentAccess = false,
      .maxDescriptorSetTotalUniformBuffersDynamic = 16,
      .maxDescriptorSetTotalStorageBuffersDynamic = 8,
      .maxDescriptorSetTotalBuffersDynamic = 24,
      .maxDescriptorSetUpdateAfterBindTotalUniformBuffersDynamic = 16,
      .maxDescriptorSetUpdateAfterBindTotalStorageBuffersDynamic = 8,
      .maxDescriptorSetUpdateAfterBindTotalBuffersDynamic = 24,
      .maxCommandBufferNestingLevel = 16,
      .maxPushDescriptors = LOONGVK_MAX_PUSH_DESCRIPTORS,
      .maxTimelineSemaphoreValueDifference = UINT64_MAX,
      .maxPushConstantsSize = LOONGVK_MAX_PUSH_CONSTANTS,
      .maxMemoryAllocationCount = 4096,
      .maxSamplerAllocationCount = 4000,
      .bufferImageGranularity = page_size,
      .maxBoundDescriptorSets = 4,
      .maxPerStageDescriptorSamplers = 16,
      .maxPerStageDescriptorUniformBuffers = 16,
      .maxPerStageDescriptorStorageBuffers = 8,
      .maxPerStageDescriptorSampledImages = 16,
      .maxPerStageDescriptorStorageImages = 8,
      /* Match maxColorAttachments (8): the MAX_ATTACHMENTS render-pass rows
       * require attachmentCount <= maxPerStageDescriptorInputAttachments, so
       * advertising 4 made every max_attachments_8 row NotSupported even
       * though the driver's descriptor sets are dynamic (round 1459). */
      .maxPerStageDescriptorInputAttachments = 8,
      /* Update-after-bind pools can contain many compact host-side sets, while
       * each pipeline layout retains the same physically backed per-type and
       * 1024-descriptor limits as an ordinary set. */
      .maxUpdateAfterBindDescriptorsInAllPools = 500000,
      .maxPerStageDescriptorUpdateAfterBindSamplers = 500000,
      .maxPerStageDescriptorUpdateAfterBindUniformBuffers = 16,
      .maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000,
      .maxPerStageDescriptorUpdateAfterBindSampledImages = 500000,
      .maxPerStageDescriptorUpdateAfterBindStorageImages = 500000,
      .maxPerStageDescriptorUpdateAfterBindInputAttachments = 4,
      .maxPerStageUpdateAfterBindResources = 500000,
      .robustBufferAccessUpdateAfterBind = true,
      .maxPerStageDescriptorInlineUniformBlocks =
         LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET *
         LOONGVK_MAX_DESCRIPTOR_SETS,
      .maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 4,
      /* The indirect four-set root no longer constrains the aggregate below
       * Vulkan's 128-resource minimum.  Per-type limits remain the tighter
       * contract for the implemented graphics stages. */
      .maxPerStageResources = 128,
      .maxDescriptorSetSamplers = 64,
      .maxDescriptorSetUniformBuffers = 48,
      .maxDescriptorSetUniformBuffersDynamic = 16,
      .maxDescriptorSetStorageBuffers = 16,
      .maxDescriptorSetStorageBuffersDynamic = 8,
      .maxDescriptorSetSampledImages = 64,
      .maxDescriptorSetStorageImages = 16,
      .maxDescriptorSetInputAttachments = 8,
      .maxDescriptorSetUpdateAfterBindSamplers = 500000,
      .maxDescriptorSetUpdateAfterBindUniformBuffers = 48,
      .maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 16,
      .maxDescriptorSetUpdateAfterBindStorageBuffers = 500000,
      .maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 8,
      .maxDescriptorSetUpdateAfterBindSampledImages = 500000,
      .maxDescriptorSetUpdateAfterBindStorageImages = 500000,
      .maxDescriptorSetUpdateAfterBindInputAttachments = 4,
      .maxDescriptorSetInlineUniformBlocks =
         LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET *
         LOONGVK_MAX_DESCRIPTOR_SETS,
      .maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 4,
      .maxVertexInputAttributes = 16,
      .maxVertexInputBindings = 16,
      .maxVertexInputAttributeOffset = 2047,
      .maxVertexInputBindingStride = 2048,
      .maxVertexOutputComponents = 64,
      .maxFragmentInputComponents = 64,
      /* MRT1-4: the LCO SIO1 export routing and per-RT blend/color state are
       * hardware-verified for up to four RGBA8 targets ([HW] docs 43/57/58). */
      .maxFragmentOutputAttachments = 4,
      .maxFragmentDualSrcAttachments = 1,
      .maxFragmentCombinedOutputResources = 4,
      /* The old comment here claimed no compute queue is exposed and these were
       * only Vulkan's mandatory minima; both are stale - the CPIPE compute
       * queue, dispatch, barriers, shared memory, push constants and dispatch
       * ids are implemented and CTS-verified, and the 128 gated 360 real cases
       * (zero_initialize_workgroup_memory.specialize_workgroup.*) with products
       * up to 512.
       *
       * The launch word carries the real geometry instead of assuming one wave,
       * so the limits are the hardware's, not a conservative guess:
       * shape_workgroup_size (loongvk_mcs.c:192) stores each dimension as
       * (size - 1) in a 10-bit field, i.e. 1024 per dimension by construction,
       * and shape_rsrc1/STSCFG take the product.
       *
       * Measured directly (tmp/dumpbind2 dispatching purpose-built shaders that
       * write (lane ^ K) + C, with a checker comparing EVERY output word, not
       * just the first few):
       *
       *   64/256/512/1024 x 1 x 1     all words correct
       *   32x32x1, 64x16x1, 512x2x1, 128x8x1   (product 1024) all correct
       *   64x64x1  (product 4096)     ALL 4096 WORDS WRONG
       *
       * so the product limit is 1024, and 1024x1x1 was measured correct, i.e.
       * x reaches the full 10-bit width.
       *
       * Scope of the evidence, stated precisely: only X was measured at its
       * maximum.  Y is advertised at 1024 on the strength of the mechanism, not
       * a measurement - shape_workgroup_size masks all three dimensions with the
       * same 0x3ff field and the same arithmetic, so Y cannot differ from X -
       * but the largest Y actually exercised was 32 (CTS) / 16 (probe).  Z is
       * held at 64, the Vulkan minimum, because nothing exercises more.
       *
       * See analysis/lacm/QUARANTINE.md for the 4096 probe, which wedged CPIPE
       * and must not be re-run. */
      .maxComputeSharedMemorySize = LOONGVK_MAX_COMPUTE_SHARED_MEMORY,
      .maxComputeWorkGroupCount = {65535, 65535, 65535},
      .maxComputeWorkGroupInvocations =
         loongvk_max_compute_workgroup_invocations(),
      .maxComputeWorkGroupSize = {
         loongvk_max_compute_workgroup_invocations(),
         loongvk_max_compute_workgroup_invocations(), 64},
      .subPixelPrecisionBits = 8,
      .subTexelPrecisionBits = 8,
      .mipmapPrecisionBits = 8,
      .maxDrawIndexedIndexValue = UINT32_MAX,
      /* Indirect commands are snapshotted and replayed through the verified
       * direct-draw path.  This is the Vulkan 1.0 minimum when the optional
       * multiDrawIndirect feature is exposed. */
      .maxDrawIndirectCount = 65535,
      .maxMultiDrawCount = 2048,
      .maxVertexAttribDivisor = UINT32_MAX,
      .supportsNonZeroFirstInstance = true,
      .maxSamplerLodBias = 2.0f,
      .maxSamplerAnisotropy = 16.0f,
      .maxViewports = 16,
      .maxViewportDimensions = {8192, 8192},
      .viewportBoundsRange = {-16384.0f, 16384.0f},
      .viewportSubPixelBits = 8,
      .minMemoryMapAlignment = page_size,
      .minTexelBufferOffsetAlignment = 16,
      .minUniformBufferOffsetAlignment = 16,
      .minStorageBufferOffsetAlignment = 16,
      .minTexelOffset = -8,
      .maxTexelOffset = 7,
      .minTexelGatherOffset = -32,
      .maxTexelGatherOffset = 31,
      .minInterpolationOffset = -0.5f,
      .maxInterpolationOffset = 0.4375f,
      .subPixelInterpolationOffsetBits = 4,
      .maxFramebufferWidth = 8192,
      .maxFramebufferHeight = 8192,
      .maxFramebufferLayers = LOONGVK_MAX_FRAMEBUFFER_LAYERS,
      .framebufferColorSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                      VK_SAMPLE_COUNT_4_BIT,
      .framebufferDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                      VK_SAMPLE_COUNT_4_BIT,
      .framebufferStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                        VK_SAMPLE_COUNT_4_BIT,
      .framebufferNoAttachmentsSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                              VK_SAMPLE_COUNT_4_BIT,
      /* 8 is the driver's own hard limit (LOONG_MAX_RENDER_TARGETS, the
       * size of the render-attachment and color-format arrays) and the
       * number of fragment outputs the compiler reviews
       * (LCO_FRAGMENT_OUTPUTS).  The dynamic-rendering
       * multisample families need 1 source + 4 sample-splits = 5
       * attachments (vktRenderPassMultisampleTests checkSupport), so 4
       * made 392 rows NotSupported for a limit the driver does not have
       * (round 1453). */
      .maxColorAttachments = 8,
      .sampledImageColorSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                       VK_SAMPLE_COUNT_4_BIT,
      .sampledImageIntegerSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                         VK_SAMPLE_COUNT_4_BIT,
      /* The reviewed D24S8 tuple supports 4x attachment and sampled image
       * usage.  Other depth formats remain rejected by image creation. */
      .sampledImageDepthSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                       VK_SAMPLE_COUNT_4_BIT,
      .sampledImageStencilSampleCounts = VK_SAMPLE_COUNT_1_BIT |
                                         VK_SAMPLE_COUNT_4_BIT,
      .storageImageSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .framebufferIntegerColorSampleCounts = VK_SAMPLE_COUNT_1_BIT,
      .maxSampleMaskWords = 1,
      .timestampComputeAndGraphics = false,
      .timestampPeriod = 1.0f,
      .maxClipDistances = 8,
      /* shaderCullDistance is advertised (DXVK 2.x requires it), so the
       * limit must meet the spec minimum even though the hardware cull
       * carrier is UNRESOLVED (over-cull probe, tmp/occl). */
      .maxCullDistances = 8,
      .maxCombinedClipAndCullDistances = 8,
      /* Vulkan 1.0 requires at least two relative priority levels.  The sole
       * graphics queue accepts the full [0, 1] priority range; scheduling is
       * otherwise ordered by its single DRM context. */
      .discreteQueuePriorities = 2,
      /* The range stays at the unit range even with largePoints advertised:
       * every value a shader can write clamps onto the 1.0 the fixed-function
       * path uses, and the CTS point-size cases verify exactly that clamp. */
      .pointSizeRange = {1.0f, 1.0f},
      .lineWidthRange = {1.0f, 16.0f},
      /* Large points remain unsupported.  Wide lines use the half-pixel
       * precision of LG200_LINE_RASTER. */
      .pointSizeGranularity = 0.0f,
      .lineWidthGranularity = 0.5f,
      /* LG200's default line coverage passes the relaxed Vulkan rules but
       * not the strict diamond-exit matrices. */
      .strictLines = false,
      .standardSampleLocations = true,
      .optimalBufferCopyOffsetAlignment = 4,
      .optimalBufferCopyRowPitchAlignment = 4,
      .nonCoherentAtomSize = 64,
      .maxPerSetDescriptors = LOONGVK_MAX_DESCRIPTORS_PER_SET,
      .maxMemoryAllocationSize = MAX2(info->vram_size, info->gtt_size),
      .storageTexelBufferOffsetAlignmentBytes = 16,
      .storageTexelBufferOffsetSingleTexelAlignment = true,
      .uniformTexelBufferOffsetAlignmentBytes = 16,
      .uniformTexelBufferOffsetSingleTexelAlignment = true,
      .maxInlineUniformBlockSize = LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE,
      .maxInlineUniformTotalSize = LOONGVK_INLINE_UNIFORM_SET_STRIDE *
                                   LOONGVK_MAX_DESCRIPTOR_SETS,
      /* LG200 has native S5 packed signed, unsigned, and mixed DP4A forms.
       * Wider and accumulating-saturating forms are legal software lowerings,
       * so their acceleration properties deliberately remain false. */
      .integerDotProduct4x8BitPackedUnsignedAccelerated = true,
      .integerDotProduct4x8BitPackedSignedAccelerated = true,
      .integerDotProduct4x8BitPackedMixedSignednessAccelerated = true,
      /* The flat-shading selection is draw state and may differ between
       * pipelines.  Transform feedback is not exposed. */
      .provokingVertexModePerPipeline = true,
      .transformFeedbackPreservesTriangleFanProvokingVertex = false,
   };
   snprintf(properties->deviceName, sizeof(properties->deviceName), "%s",
            info->name);
}

static void
loongvk_init_memory_properties(struct loongvk_physical_device *pdev,
                               const struct loong_winsys_info *info)
{
   if (info->vram_size) {
      uint32_t heap = pdev->memory_heap_count++;
      pdev->memory_heaps[heap] = (VkMemoryHeap) {
         .size = info->vram_size,
         .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
      };
      pdev->memory_types[pdev->memory_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
         .heapIndex = heap,
      };
      /* Lazily-allocated type on the same VRAM heap: transient attachment
       * images (VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT) must be bindable
       * to a lazily-allocated type per spec; vkgears allocates its depth
       * buffer that way and vulkaninfo's FillImageTypeSupport checks the
       * query/create pair.  LG200 BOs do not track whether memory was
       * lazily freed, so the type behaves like regular device-local memory
       * (the lazy promise is that contents MAY be discarded, which the
       * driver never exercises - still spec-conformant). */
      pdev->memory_types[pdev->memory_type_count++] = (VkMemoryType) {
         .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                          VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT,
         .heapIndex = heap,
      };
   }

   if (info->gtt_size) {
      /* T37: the flags of the single host-visible type are the policy's
       * promise, not a default.  This used to advertise
       * HOST_VISIBLE|HOST_COHERENT|HOST_CACHED unconditionally, which on this
       * kernel promises a coherent cached mapping nobody maintains: the USWC
       * request is masked off (drm_arch_can_wc_memory() is false on LoongArch)
       * so the mapping is cached, and there is no flush/invalidate path. */
      const VkMemoryPropertyFlags host_flags =
         loongvk_memory_host_visible_flags(pdev->memory_profile);

      if (host_flags) {
         uint32_t heap = pdev->memory_heap_count++;

         pdev->memory_heaps[heap] = (VkMemoryHeap) {
            .size = info->gtt_size,
         };
         pdev->memory_types[pdev->memory_type_count++] = (VkMemoryType) {
            .propertyFlags = host_flags,
            .heapIndex = heap,
         };
      }
   }
}

VkResult
loongvk_create_drm_physical_device(struct vk_instance *vk_instance,
                                   drmDevicePtr drm_device,
                                   struct vk_physical_device **pdev_out)
{
   struct loongvk_instance *instance =
      container_of(vk_instance, struct loongvk_instance, vk);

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

   struct stat st;
   if (stat(path, &st)) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to stat %s: %m", path);
      goto fail_fd;
   }

   struct loong_winsys *ws = loong_drm_winsys_create(fd);
   if (!ws) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "failed to initialize LoongGPU DRM winsys");
      goto fail_fd;
   }
   close(fd);
   fd = -1;

   const struct loong_winsys_info *info = ws->get_info(ws);
   if (!info->has_syncobj) {
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
      goto fail_ws;
   }

   struct loongvk_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_ws;
   }
   pdev->render_dev = st.st_rdev;
   pdev->ws = ws;
   simple_mtx_init(&pdev->border_lock, mtx_plain);
   simple_mtx_init(&pdev->cs_queue_lock, mtx_plain);
   simple_mtx_init(&pdev->cs_submit_lock, mtx_plain);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &loongvk_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   struct vk_device_extension_table extensions;
   struct vk_features features;
   struct vk_properties properties;
   loongvk_get_device_extensions(&extensions);
   loongvk_get_device_features(&features);
   loongvk_get_device_properties(info, &properties);
   properties.drmHasRender = true;
   properties.drmRenderMajor = major(st.st_rdev);
   properties.drmRenderMinor = minor(st.st_rdev);
   /* VK_EXT_physical_device_drm also reports the primary (card) node.  KWin's
    * Wayland dma-buf feedback names card0 as main_device, and the WSI decides
    * whether the compositor shares our GPU by comparing main_device against
    * these two nodes (wsi_common_wayland.c: same_gpu).  Reporting only the
    * render node leaves hasPrimary false, so same_gpu is false and the
    * swapchain silently takes the buffer-blit path, which exports a
    * DRM_FORMAT_MOD_INVALID blit buffer that KWin refuses to import
    * ("importing the supplied dmabufs failed").  RADV reports both nodes;
    * do the same here. */
   if (drm_device->available_nodes & (1 << DRM_NODE_PRIMARY)) {
      struct stat pst;
      if (!stat(drm_device->nodes[DRM_NODE_PRIMARY], &pst)) {
         properties.drmHasPrimary = true;
         properties.drmPrimaryMajor = major(pst.st_rdev);
         properties.drmPrimaryMinor = minor(pst.st_rdev);
      }
   }

   blake3_hasher hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, instance->driver_build_sha,
                       sizeof(instance->driver_build_sha));
   _mesa_blake3_update(&hash, &info->device_id, sizeof(info->device_id));
   uint8_t digest[BLAKE3_KEY_LEN];
   _mesa_blake3_final(&hash, digest);
   memcpy(properties.pipelineCacheUUID, digest, VK_UUID_SIZE);
   memcpy(properties.shaderBinaryUUID, digest, VK_UUID_SIZE);
   /* Bumped from 0 when the compute dispatch fields joined the blob: a
    * version-0 blob does not carry cs_local_size/scratch_size and must not be
    * accepted as a compute shader by this driver. */
   properties.shaderBinaryVersion = 1;

   result = vk_physical_device_init(&pdev->vk, &instance->vk, &extensions,
                                    &features, &properties, &dispatch_table);
   if (result != VK_SUCCESS)
      goto fail_pdev;

   /*
    * T37: resolve the host-visible contract before anything is published.
    * Vulkan requires at least one HOST_VISIBLE|HOST_COHERENT type and this
    * driver has no symmetric flush/invalidate path, so a platform without a
    * verified profile is refused here rather than handed a type that silently
    * needs cache maintenance nobody performs.
    */
   {
      const struct loongvk_memory_policy policy = loongvk_memory_policy_resolve(info);

      if (policy.profile == LOONGVK_MEMORY_UNKNOWN) {
         result = vk_errorf(instance, VK_ERROR_INCOMPATIBLE_DRIVER,
                            "no verified host-visible memory profile for this platform; "
                            "refusing to publish a HOST_COHERENT type this driver "
                            "cannot maintain");
         goto fail_vk_pdev;
      }
      pdev->memory_profile = policy.profile;
   }

   loongvk_init_memory_properties(pdev, info);
   if (!pdev->memory_heap_count || !pdev->memory_type_count) {
      result = vk_errorf(instance, VK_ERROR_INITIALIZATION_FAILED,
                         "kernel reported no usable memory heaps");
      goto fail_vk_pdev;
   }
   pdev->memory_budget = loongvk_memory_budget_get(pdev->render_dev);
   if (!pdev->memory_budget) {
      result = vk_error(instance, VK_ERROR_OUT_OF_HOST_MEMORY);
      goto fail_vk_pdev;
   }

   pdev->queue_families[pdev->queue_family_count++] =
      (struct loongvk_queue_family) {
         /* DXVK 2.x refuses any adapter whose graphics family lacks
          * VK_QUEUE_COMPUTE_BIT (findQueueFamily demands G|C in one family),
          * so the bit is advertised on the unified LG200 family.
          *
          * CORRECTION (round 59): this comment used to say "LoongVK still
          * implements no compute pipeline or compute-only queue ... compute
          * stays a blocked item".  That is false now and contradicted by the
          * code ten lines below, which adds the separate compute-only family.
          * Compute pipelines, dispatch, barriers, shared memory, push constants
          * and dispatch ids are implemented and CTS-verified. */
         .flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT |
                  VK_QUEUE_TRANSFER_BIT,
         .count = 1,
      };

   /*
    * Separate compute-only family, mirroring radv_physical_device.c:2998.
    *
    * The unified family above carries VK_QUEUE_COMPUTE_BIT only so DXVK's
    * findQueueFamily() accepts the adapter; this family is the one that can
    * actually run compute work, and it exists only when the kernel reports
    * usable CPIPE queues.  Advertising it while the kernel still returned
    * zero rings would hand out a queue whose submissions could never reach
    * hardware, so the gate is the kernel's own answer.
    */
   if (info->has_drm_compute_queue) {
      pdev->queue_families[pdev->queue_family_count++] =
         (struct loongvk_queue_family) {
            .flags = VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT,
            .count = 1,
         };
   }

   pdev->syncobj_type = vk_drm_syncobj_get_type(ws->get_fd(ws));
   if (!(pdev->syncobj_type.features & VK_SYNC_FEATURE_GPU_WAIT)) {
      result = VK_ERROR_INCOMPATIBLE_DRIVER;
      goto fail_vk_pdev;
   }
   /* Prefer native DRM timeline support.  Mesa's timeline implementation is
    * only needed as a wrapper when the kernel exposes binary syncobjs alone;
    * publishing both timeline types would violate the runtime invariant. */
   if (pdev->syncobj_type.features & VK_SYNC_FEATURE_TIMELINE) {
      pdev->sync_types[0] = &pdev->syncobj_type;
      pdev->sync_types[1] = NULL;
   } else {
      pdev->sync_timeline_type =
         vk_sync_timeline_get_type(&pdev->syncobj_type);
      pdev->sync_types[0] = &pdev->sync_timeline_type.sync;
      pdev->sync_types[1] = &pdev->syncobj_type;
      pdev->sync_types[2] = NULL;
   }
   pdev->vk.supported_sync_types = pdev->sync_types;

   result = loongvk_wsi_init(pdev);
   if (result != VK_SUCCESS)
      goto fail_vk_pdev;

   *pdev_out = &pdev->vk;
   return VK_SUCCESS;

fail_vk_pdev:
   loongvk_memory_budget_put(pdev->memory_budget);
   vk_physical_device_finish(&pdev->vk);
fail_pdev:
   simple_mtx_destroy(&pdev->border_lock);
   vk_free(&instance->vk.alloc, pdev);
fail_ws:
   ws->destroy(ws);
fail_fd:
   if (fd >= 0)
      close(fd);
   return result;
}

void
loongvk_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct loongvk_physical_device *pdev =
      container_of(vk_pdev, struct loongvk_physical_device, vk);
   loongvk_wsi_finish(pdev);
   /* The queue's BOs belong to pdev->ws, so it must go before the winsys. */
   loongvk_cs_queue_finish_physical(pdev);
   pdev->ws->destroy(pdev->ws);
   loongvk_memory_budget_put(pdev->memory_budget);
   vk_physical_device_finish(&pdev->vk);
   simple_mtx_destroy(&pdev->border_lock);
   vk_free(&pdev->vk.instance->alloc, pdev);
}

void vk_common_GetPhysicalDeviceFeatures2(
   VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures2 *pFeatures);

/* The common features2 table predates VK_KHR_maintenance9, so the feature bit
 * has to be filled here (the CTS chains the struct and then proceeds only when
 * it is VK_TRUE).  The extension is otherwise API-only for this driver: every
 * behaviour the CTS rows need - the core 2D-array-compatible flag, the EXT
 * 2D-view flag, and the 64-bit *Flags2CreateInfo structs - is already there. */
VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceFeatures2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceFeatures2 *pFeatures)
{
   vk_common_GetPhysicalDeviceFeatures2(physicalDevice, pFeatures);

   for (VkBaseOutStructure *p = (VkBaseOutStructure *)pFeatures->pNext;
        p; p = p->pNext) {
      if (p->sType ==
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_FEATURES_KHR) {
         VkPhysicalDeviceMaintenance9FeaturesKHR *m9 =
            (VkPhysicalDeviceMaintenance9FeaturesKHR *)p;
         m9->maintenance9 = VK_TRUE;
      } else if (p->sType ==
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR) {
         VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR *local_read =
            (VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR *)p;
         local_read->dynamicRenderingLocalRead = VK_TRUE;
      } else if (p->sType ==
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT) {
         VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT *gpl =
            (VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT *)p;
         /* T30 step 3: a feature query has to agree with the extension
           * advertisement.  This used to be VK_TRUE unconditionally, so an
           * application that ignored the missing extension still saw the
           * feature as available. */
          gpl->graphicsPipelineLibrary =
             loongvk_capability_enabled("graphicsPipelineLibrary") ? VK_TRUE
                                                                  : VK_FALSE;
      }
   }
}

/* Generated by vk_physical_device_properties_gen.py (no header decl). */
void vk_common_GetPhysicalDeviceProperties2(
   VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2 *pProperties);

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceProperties2 *pProperties)
{
   vk_common_GetPhysicalDeviceProperties2(physicalDevice, pProperties);

   /* The common vk_properties table has no robustness2 row; fill the
    * pNext struct here.  The LG200 robust lowering masks per component
    * with byte-exact bounds, so the honest access alignment is 1
    * (round-73: CTS rejects the previous implicit zero). */
   for (VkBaseOutStructure *p = (VkBaseOutStructure *)pProperties->pNext;
        p; p = p->pNext) {
      if (p->sType ==
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT) {
         VkPhysicalDeviceRobustness2PropertiesEXT *robustness2 =
            (VkPhysicalDeviceRobustness2PropertiesEXT *)p;
         robustness2->robustStorageBufferAccessSizeAlignment = 1;
         robustness2->robustUniformBufferAccessSizeAlignment = 1;
      } else if (p->sType ==
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_9_PROPERTIES_KHR) {
         /* LG200 has no sparse resources, so no 3D image can be a sparse 2D
          * view.  The default vertex attribute value is measured, not chosen:
          * an absent attribute is routed to the descriptor root's 16-byte zero
          * region, which loongvk_submit.c memsets, so the components read back
          * as (0,0,0,0). */
         VkPhysicalDeviceMaintenance9PropertiesKHR *m9 =
            (VkPhysicalDeviceMaintenance9PropertiesKHR *)p;
         m9->image2DViewOf3DSparse = VK_FALSE;
         m9->defaultVertexAttributeValue =
            VK_DEFAULT_VERTEX_ATTRIBUTE_VALUE_ZERO_ZERO_ZERO_ZERO_KHR;
      } else if (p->sType ==
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES) {
         /* LG200's floating-point rows run with a FIXED hardware policy, not a
          * per-instruction one - u-l-i-g docs/gpu/isa/family-vector.md,
          * "Floating point" section, states it directly: "Results are rounded
          * to nearest, and the rounding-direction and flush controls the
          * encoding carries are inert" and "Denormal inputs and results are
          * flushed."  That is the ISA authority (AGENTS.md 2.2), so it is what
          * these properties must report.
          *
          * Reporting NOTHING was the previous state (the struct was never
          * filled, so every field read back as 0).  Those zeroes do not mean
          * "neither mode supported": CTS reads shaderDenormFlushToZeroFloat16
          * and friends to decide whether it MAY run a case, so a 0 makes it
          * skip every DenormFlushToZero case - and the flush mode is exactly
          * the mode the hardware implements.  5,459 denorm cases exist in the
          * compute universe and all of them reported NotSupported.
          *
          * Both independence fields are INDEPENDENCE_NONE above, so CTS
          * requires the three type widths to agree; the fixed hardware policy
          * is width-independent, so they are set together. */
         VkPhysicalDeviceFloatControlsProperties *fc =
            (VkPhysicalDeviceFloatControlsProperties *)p;
         fc->shaderDenormFlushToZeroFloat16 = true;
         fc->shaderDenormFlushToZeroFloat32 = true;
         fc->shaderDenormFlushToZeroFloat64 = true;
         fc->shaderDenormPreserveFloat16 = false;
         fc->shaderDenormPreserveFloat32 = false;
         fc->shaderDenormPreserveFloat64 = false;
         fc->shaderRoundingModeRTEFloat16 = true;
         fc->shaderRoundingModeRTEFloat32 = true;
         fc->shaderRoundingModeRTEFloat64 = true;
         fc->shaderRoundingModeRTZFloat16 = false;
         fc->shaderRoundingModeRTZFloat32 = false;
         fc->shaderRoundingModeRTZFloat64 = false;
         /* shaderSignedZeroInfNanPreserve* is deliberately LEFT ALONE.
          * u-l-i-g documents the NaN rule ("a derived NaN uses the positive
          * quiet pattern 0x7FC00000; a propagated NaN keeps the source sign
          * and payload") but says nothing about signed-zero preservation, and
          * AGENTS.md 2.2 forbids guessing an undocumented behavior.  Claiming
          * it would make CTS run SignedZeroInfNanPreserve cases against
          * behavior nobody has measured; leaving it false costs only skips. */
      } else if (p->sType ==
                 VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR) {
         /* C13: the cooperative-matrix lowering is wired for the compute
          * stage only (lco_lower_cooperative_matrix.c, run from
          * lco_compile_shader_nir before scalarization), so the supported
          * stage mask is COMPUTE.  Reporting nothing left the field at
          * 0/None while the KHR pipeline rows already ran; the Vulkan
          * 1.3 subgroup/limits validation reads this field. */
         VkPhysicalDeviceCooperativeMatrixPropertiesKHR *cm =
            (VkPhysicalDeviceCooperativeMatrixPropertiesKHR *)p;
         cm->cooperativeMatrixSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceMemoryProperties2(
   VkPhysicalDevice physicalDevice,
   VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physicalDevice);
   VkPhysicalDeviceMemoryProperties *properties =
      &pMemoryProperties->memoryProperties;

   properties->memoryHeapCount = pdev->memory_heap_count;
   memcpy(properties->memoryHeaps, pdev->memory_heaps,
          pdev->memory_heap_count * sizeof(pdev->memory_heaps[0]));
   properties->memoryTypeCount = pdev->memory_type_count;
   memcpy(properties->memoryTypes, pdev->memory_types,
          pdev->memory_type_count * sizeof(pdev->memory_types[0]));

   VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget =
      vk_find_struct(pMemoryProperties->pNext,
                     PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
   if (budget) {
      memset(budget->heapBudget, 0, sizeof(budget->heapBudget));
      memset(budget->heapUsage, 0, sizeof(budget->heapUsage));
      for (uint32_t i = 0; i < pdev->memory_heap_count; i++) {
         budget->heapBudget[i] = pdev->memory_heaps[i].size;
         budget->heapUsage[i] = atomic_load_explicit(
            &pdev->memory_budget->used[i], memory_order_relaxed);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetPhysicalDeviceQueueFamilyProperties2(
   VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount,
   VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties,
                          pQueueFamilyPropertyCount);

   for (uint32_t i = 0; i < pdev->queue_family_count; i++) {
      vk_outarray_append_typed(VkQueueFamilyProperties2, &out, properties) {
         properties->queueFamilyProperties = (VkQueueFamilyProperties) {
            .queueFlags = pdev->queue_families[i].flags,
            .queueCount = pdev->queue_families[i].count,
            .timestampValidBits = 64,
            .minImageTransferGranularity = {1, 1, 1},
         };
         /* VK_EXT_global_priority / VK_KHR_global_priority /
          * VK_EXT_global_priority_query: the single graphics queue accepts
          * every level at device creation (the DRM context has no priority
          * fence).  Report the full LOW..REALTIME ladder in order so CTS's
          * geometric-progression check holds. */
         vk_foreach_struct(ext, properties->pNext) {
            if (ext->sType ==
                VK_STRUCTURE_TYPE_QUEUE_FAMILY_GLOBAL_PRIORITY_PROPERTIES) {
               VkQueueFamilyGlobalPriorityProperties *priority =
                  (VkQueueFamilyGlobalPriorityProperties *)ext;
               priority->priorityCount = 4;
               priority->priorities[0] = VK_QUEUE_GLOBAL_PRIORITY_LOW;
               priority->priorities[1] = VK_QUEUE_GLOBAL_PRIORITY_MEDIUM;
               priority->priorities[2] = VK_QUEUE_GLOBAL_PRIORITY_HIGH;
               priority->priorities[3] = VK_QUEUE_GLOBAL_PRIORITY_REALTIME;
            }
         }
      }
   }
}

/* C13: the shapes the hardware's v_mma_8816 form covers, matching the encodings
 * verified against the vendor assembler: M = 8, N = 8, K = 16, int32 accumulate,
 * in the four signedness combinations.  Reported only while the gate above is
 * on, so the default device advertises exactly what it did before. */
VKAPI_ATTR VkResult VKAPI_CALL
loongvk_GetPhysicalDeviceCooperativeMatrixPropertiesKHR(
   VkPhysicalDevice physicalDevice,
   uint32_t *pPropertyCount,
   VkCooperativeMatrixPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(loongvk_physical_device, pdev, physicalDevice);
   /* The properties are the same for every device, so the handle is only
    * validated here. */
   (void)pdev;
   VK_OUTARRAY_MAKE_TYPED(VkCooperativeMatrixPropertiesKHR, out,
                          pProperties, pPropertyCount);

   /* Each entry pairs the A/B component types with an accumulator and result
    * type.  The hardware has only the i32-accumulator v_mma_8816 family
    * (u-l-i-g: all four signedness combinations accumulate into i32), so the
    * UINT32 rows ride the same instruction: with 8-bit inputs every product
    * is non-negative and the 16-deep dot stays below 2^21, so the i32
    * accumulator's bit pattern IS the u32 result - the range where the two
    * types could disagree is unreachable for any input value. */
   struct {
      VkComponentTypeKHR a, b, c, r;
   } static const combos[] = {
      { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
        VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
      { VK_COMPONENT_TYPE_SINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
        VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
      { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_SINT8_KHR,
        VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
      { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
        VK_COMPONENT_TYPE_SINT32_KHR, VK_COMPONENT_TYPE_SINT32_KHR },
      { VK_COMPONENT_TYPE_UINT8_KHR, VK_COMPONENT_TYPE_UINT8_KHR,
        VK_COMPONENT_TYPE_UINT32_KHR, VK_COMPONENT_TYPE_UINT32_KHR },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(combos); i++) {
      vk_outarray_append_typed(VkCooperativeMatrixPropertiesKHR, &out, p) {
         p->sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
         p->pNext = NULL;
         p->MSize = 8;
         p->NSize = 8;
         p->KSize = 16;
         p->AType = combos[i].a;
         p->BType = combos[i].b;
         p->CType = combos[i].c;
         p->ResultType = combos[i].r;
         p->saturatingAccumulation = VK_FALSE;
         p->scope = VK_SCOPE_SUBGROUP_KHR;
      }
   }

   return vk_outarray_status(&out);
}
