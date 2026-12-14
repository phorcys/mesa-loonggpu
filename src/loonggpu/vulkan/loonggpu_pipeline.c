/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Shader modules and compute pipelines.
 *
 * The SPIR-V is kept verbatim; lowering it to LCO and filling the kernel
 * descriptor belongs to the compiler integration step.  A pipeline therefore
 * knows its shader and its workgroup size, and Pipeline creation fails
 * explicitly while that step is missing rather than handing out a pipeline
 * that would dispatch garbage.
 */
#include "loong_descriptor.h"

#include "vk_format.h"
#include "loonggpu_blend.h"
#include "loonggpu_format.h"
#include "loonggpu_gfx_root.h"
#include "loonggpu_private.h"

#include <string.h>

#include "vk_alloc.h"

#include "loonggpu_shader.h"

#include "loonggpu_entrypoints.h"
#include "loonggpu_cs_limits.h"
#include "lco_flags.h"

#include "compiler/spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/os_time.h"
#include "util/mesa-blake3.h"
#include "vk_pipeline.h"
#include "vk_pipeline_cache.h"
#include "vk_render_pass.h"
#include "vk_util.h"

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateShaderModule(VkDevice _device,
                            const VkShaderModuleCreateInfo *pCreateInfo,
                            const VkAllocationCallbacks *pAllocator,
                            VkShaderModule *pShaderModule)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);

   if (!pCreateInfo->codeSize || (pCreateInfo->codeSize & 3))
      return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);

   struct loonggpu_shader *shader =
      vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*shader), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!shader)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   vk_object_base_init(&device->vk, &shader->base, VK_OBJECT_TYPE_SHADER_MODULE);

   shader->spirv = vk_alloc2(&device->vk.alloc, pAllocator,
                             pCreateInfo->codeSize, 8,
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!shader->spirv) {
      vk_object_base_finish(&shader->base);
      vk_free2(&device->vk.alloc, pAllocator, shader);
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   memcpy(shader->spirv, pCreateInfo->pCode, pCreateInfo->codeSize);
   shader->spirv_size = pCreateInfo->codeSize;

   *pShaderModule = loonggpu_shader_to_handle(shader);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyShaderModule(VkDevice _device, VkShaderModule _shader,
                             const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_shader, shader, _shader);

   if (!shader)
      return;

   vk_free2(&device->vk.alloc, pAllocator, shader->spirv);
   vk_object_base_finish(&shader->base);
   vk_free2(&device->vk.alloc, pAllocator, shader);
}

static struct loonggpu_shader_layout
loonggpu_shader_layout(struct loonggpu_device *device, VkPipelineLayout handle)
{
   VK_FROM_HANDLE(loonggpu_pipeline_layout, layout, handle);
   struct loonggpu_shader_layout result = {
      .set_count = layout->vk.set_count,
      .non_seamless_cube = device->vk.enabled_features.nonSeamlessCubeMap,
      .sampler_anisotropy = device->vk.enabled_features.samplerAnisotropy,
      .sampler_minmax = device->vk.enabled_features.samplerFilterMinmax ||
                        device->vk.enabled_extensions.EXT_sampler_filter_minmax,
   };
   for (uint32_t i = 0; i < result.set_count; i++) {
      struct loonggpu_descriptor_set_layout *set =
         container_of(layout->vk.set_layouts[i], struct loonggpu_descriptor_set_layout, vk);
      result.binding_count[i] = set->binding_count;
      result.bindings[i] = set->bindings;
      for (unsigned j = 0; j < set->binding_count; j++) {
         if (set->bindings[j].conversions)
            result.lower_ycbcr = loonggpu_lower_ycbcr;
      }
   }
   return result;
}

/* The cache owns the compiled bytes and their immutable device-local upload.
 * Only the bytes and launch metadata are serialized. */
struct loonggpu_cached_compute {
   struct vk_pipeline_cache_object base;
   /* The cache keys its set on this memory, so the object owns a copy. */
   blake3_hash key;
   struct loonggpu_compute_shader shader;
   struct loonggpu_vk_compute_pipeline *program;
};

static const struct vk_pipeline_cache_object_ops loonggpu_compute_cache_ops;

static VkResult
loonggpu_compute_program_upload(struct loonggpu_device *device,
                                struct loonggpu_cached_compute *cached)
{
   const struct loonggpu_compute_shader *s = &cached->shader;
   return loonggpu_vk_compute_pipeline_create(device->core, s->code, s->code_size,
                                              s->local_size, s->num_sgprs, s->num_vgprs,
                                              s->shared_size, s->scratch_size,
                                              &cached->program);
}

static bool
loonggpu_compute_cache_serialize(struct vk_pipeline_cache_object *object,
                                 struct blob *blob)
{
   struct loonggpu_cached_compute *cached =
      container_of(object, struct loonggpu_cached_compute, base);
   const struct loonggpu_compute_shader *s = &cached->shader;

   if (!lco_target_is_lg200(s->target) || s->code_size > UINT32_MAX)
      return false;
   blob_write_uint32(blob, s->target.generation);
   blob_write_uint32(blob, s->target.revision);
   blob_write_uint32(blob, s->target.isa_schema);
   blob_write_uint32(blob, s->target.abi_version);
   blob_write_uint32(blob, (uint32_t)s->code_size);
   blob_write_uint32(blob, s->num_sgprs);
   blob_write_uint32(blob, s->num_vgprs);
   blob_write_uint32(blob, s->shared_size);
   blob_write_uint32(blob, s->scratch_size);
   for (unsigned i = 0; i < 3; i++)
      blob_write_uint32(blob, s->local_size[i]);
   blob_write_uint32(blob, s->api_workgroup_invocations);
   blob_write_uint64(blob, s->sampled_slots);
   blob_write_bytes(blob, s->code, s->code_size);
   return true;
}

static struct vk_pipeline_cache_object *
loonggpu_compute_cache_deserialize(struct vk_pipeline_cache *cache,
                                   const void *key_data, size_t key_size,
                                   struct blob_reader *blob)
{
   struct loonggpu_cached_compute *cached = calloc(1, sizeof(*cached));
   uint32_t code_size;

   if (!cached)
      return NULL;
   cached->shader.target.generation = blob_read_uint32(blob);
   cached->shader.target.revision = blob_read_uint32(blob);
   cached->shader.target.isa_schema = blob_read_uint32(blob);
   cached->shader.target.abi_version = blob_read_uint32(blob);
   code_size = blob_read_uint32(blob);
   cached->shader.code_size = code_size;
   cached->shader.num_sgprs = blob_read_uint32(blob);
   cached->shader.num_vgprs = blob_read_uint32(blob);
   cached->shader.shared_size = blob_read_uint32(blob);
   cached->shader.scratch_size = blob_read_uint32(blob);
   for (unsigned i = 0; i < 3; i++)
      cached->shader.local_size[i] = blob_read_uint32(blob);
   cached->shader.api_workgroup_invocations = blob_read_uint32(blob);
   cached->shader.sampled_slots = blob_read_uint64(blob);
   const void *code = blob_read_bytes(blob, code_size);
   if (!lco_target_is_lg200(cached->shader.target) ||
       blob->overrun || blob->current != blob->end || !code_size ||
       code_size % (2 * sizeof(uint32_t)) ||
       !cached->shader.api_workgroup_invocations ||
       cached->shader.api_workgroup_invocations > LOONGGPU_MAX_LOGICAL_INVOCATIONS ||
       key_size != sizeof(cached->key)) {
      free(cached);
      return NULL;
   }
   cached->shader.code = malloc(code_size);
   if (!cached->shader.code) {
      free(cached);
      return NULL;
   }
   memcpy(cached->shader.code, code, code_size);
   struct loonggpu_device *device =
      container_of(cache->base.device, struct loonggpu_device, vk);
   if (loonggpu_compute_program_upload(device, cached) != VK_SUCCESS) {
      free(cached->shader.code);
      free(cached);
      return NULL;
   }
   memcpy(cached->key, key_data, sizeof(cached->key));
   vk_pipeline_cache_object_init(cache->base.device, &cached->base,
                                 &loonggpu_compute_cache_ops, cached->key,
                                 sizeof(cached->key));
   return &cached->base;
}

static void
loonggpu_compute_cache_destroy(struct vk_device *device,
                               struct vk_pipeline_cache_object *object)
{
   struct loonggpu_cached_compute *cached =
      container_of(object, struct loonggpu_cached_compute, base);

   struct loonggpu_device *dev = container_of(device, struct loonggpu_device, vk);
   loonggpu_vk_compute_pipeline_destroy(dev->core, cached->program);
   free(cached->shader.code);
   free(cached);
}

static const struct vk_pipeline_cache_object_ops loonggpu_compute_cache_ops = {
   .serialize = loonggpu_compute_cache_serialize,
   .deserialize = loonggpu_compute_cache_deserialize,
   .destroy = loonggpu_compute_cache_destroy,
};

static void
loonggpu_hash_specialization(struct mesa_blake3 *hash, const struct nir_spirv_specialization *spec)
{
   const uint32_t count = spec ? spec->num_entries : 0;
   _mesa_blake3_update(hash, &count, sizeof(count));
   for (uint32_t i = 0; i < count; ++i) {
      const struct nir_spirv_specialization_entry *entry = &spec->entries[i];
      _mesa_blake3_update(hash, &entry->id, sizeof(entry->id));
      _mesa_blake3_update(hash, &entry->size, sizeof(entry->size));
      _mesa_blake3_update(hash, entry->data, entry->size);
   }
}

static void
loonggpu_hash_compile_policy(struct mesa_blake3 *hash,
                             const struct loonggpu_layout_key *layout)
{
   const struct lco_target_id target = LCO_LG200_TARGET_INIT;
   const uint32_t fields[] = {
      target.generation, target.revision, target.isa_schema, target.abi_version,
      lco_codegen_fingerprint(), layout->set_count,
   };
   _mesa_blake3_update(hash, fields, sizeof(fields));
   _mesa_blake3_update(hash, layout->prefixes,
                       layout->set_count * sizeof(layout->prefixes[0]));
}

/* The key includes the shader, entry point, specialization, resource layout
 * and the policy used for buffer accesses. */
static void
loonggpu_compute_pipeline_key(blake3_hash key, const uint32_t *spirv,
                              size_t spirv_size,
                              const struct loonggpu_layout_key *layout_key,
                              const char *entry, const struct nir_spirv_specialization *spec,
                              bool robust_buffer_access, bool robust_image_access,
                              const struct loonggpu_shader_layout *descriptors)
{
   struct mesa_blake3 hash;

   _mesa_blake3_init(&hash);
   const uint32_t policy[] = {8, robust_buffer_access, robust_image_access,
                              descriptors->sampler_minmax, descriptors->sampler_anisotropy,
                              descriptors->non_seamless_cube, descriptors->lower_wide_workgroups};
   _mesa_blake3_update(&hash, policy, sizeof(policy));
   _mesa_blake3_update(&hash, spirv, spirv_size);
   loonggpu_hash_specialization(&hash, spec);
   loonggpu_hash_compile_policy(&hash, layout_key);
   if (entry)
      _mesa_blake3_update(&hash, entry, strlen(entry) + 1);
   _mesa_blake3_final(&hash, key);
}

/* LOONGGPU_DUMP_SPV=<dir> keeps every module the application hands over, so a
 * shader that only fails in game can be compiled offline unchanged.  DXVK under
 * LOONGGPU_DXVK_COMPAT passes its shaders inline through maintenance5 and never
 * calls vkCreateShaderModule, so both paths dump here. */
static void
loonggpu_dump_spv(const void *code, size_t size)
{
   const char *dir = getenv("LOONGGPU_DUMP_SPV");
   static unsigned dumped;
   char path[512];
   FILE *file;

   if (!dir || !code || !size)
      return;
   /* Wine runs DXVK in more than one process and every process numbers its
    * own modules, so the pid is part of the name: without it a shader that
    * only the game compiles can be overwritten by the same ordinal from a
    * helper process, which is exactly the one worth looking at. */
   snprintf(path, sizeof(path), "%s/module_%u_%04u.spv", dir,
            (unsigned)getpid(), __atomic_fetch_add(&dumped, 1, __ATOMIC_RELAXED));
   file = fopen(path, "wb");
   if (!file)
      return;
   fwrite(code, 1, size, file);
   fclose(file);
   fprintf(stderr, "loonggpu: dump[%u] %s bytes=%zu\n", (unsigned)getpid(), path, size);
}

static const uint32_t *
loonggpu_stage_spirv(const struct loonggpu_device *device,
                     const VkPipelineShaderStageCreateInfo *stage, size_t *size)
{
   const struct loonggpu_shader *module = loonggpu_shader_from_handle(stage->module);
   if (module) {
      loonggpu_dump_spv(module->spirv, module->spirv_size);
      *size = module->spirv_size;
      return module->spirv;
   }

   const VkShaderModuleCreateInfo *info =
      vk_find_struct_const(stage->pNext, SHADER_MODULE_CREATE_INFO);
   if (!device->vk.enabled_features.maintenance5 || !info ||
       !info->codeSize || info->codeSize % sizeof(uint32_t))
      return NULL;

   *size = info->codeSize;
   loonggpu_dump_spv(info->pCode, info->codeSize);
   return info->pCode;
}

static VkResult
loonggpu_compile_error(struct loonggpu_compile_result result)
{
   return result.status == LCO_ERROR_OUT_OF_MEMORY ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_ERROR_UNKNOWN;
}

static const VkPipelineCreationFeedbackCreateInfo *
loonggpu_init_feedback(const void *next)
{
   const VkPipelineCreationFeedbackCreateInfo *info =
      vk_find_struct_const(next, PIPELINE_CREATION_FEEDBACK_CREATE_INFO);
   if (info) {
      *info->pPipelineCreationFeedback = (VkPipelineCreationFeedback){0};
      for (uint32_t i = 0; i < info->pipelineStageCreationFeedbackCount; i++)
         info->pPipelineStageCreationFeedbacks[i] = (VkPipelineCreationFeedback){0};
   }
   return info;
}

static VkPipelineCreationFeedback
loonggpu_creation_feedback(int64_t start, bool cache_hit)
{
   VkPipelineCreationFeedback feedback = {
      .flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT,
      .duration = os_time_get_nano() - start,
   };
   if (cache_hit)
      feedback.flags |= VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
   return feedback;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateComputePipelines(VkDevice _device, VkPipelineCache pipelineCache,
                                uint32_t createInfoCount,
                                const VkComputePipelineCreateInfo *pCreateInfos,
                                const VkAllocationCallbacks *pAllocator,
                                VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   const bool robust = device->vk.enabled_features.robustBufferAccess;
   const bool robust_image = device->vk.enabled_features.robustImageAccess;
   VkResult batch_result = VK_SUCCESS;
   bool stopped = false;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];
      const VkPipelineCreationFeedbackCreateInfo *feedback = loonggpu_init_feedback(ci->pNext);
      pPipelines[i] = VK_NULL_HANDLE;
      if (stopped)
         continue;
      const int64_t start = feedback ? os_time_get_nano() : 0;
      const VkPipelineCreateFlags2 flags = vk_compute_pipeline_create_flags(ci);
      struct loonggpu_pipeline *pipeline;
      VkResult result;

      if (ci->layout == VK_NULL_HANDLE) {
         result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                            "compute pipeline requires a pipeline layout");
         goto fail;
      }

      size_t spirv_size;
      const uint32_t *spirv = loonggpu_stage_spirv(device, &ci->stage, &spirv_size);
      if (!spirv) {
         result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
         goto fail;
      }

      struct loonggpu_shader_layout descriptors = loonggpu_shader_layout(device, ci->layout);
      const uint64_t drm_features = loonggpu_winsys_info(device->core->ws)->features;
      descriptors.lower_wide_workgroups =
         !(drm_features & DRM_LOONGGPU_FEATURE_COMPUTE_WORKGROUP_512);
      struct vk_pipeline_cache *cache =
         pipelineCache != VK_NULL_HANDLE ? vk_pipeline_cache_from_handle(pipelineCache) : NULL;
      struct loonggpu_layout_key layout_key =
         loonggpu_pipeline_layout_from_handle(ci->layout)->key;
      blake3_hash key = {0};
      struct vk_pipeline_cache_object *cached_object = NULL;

      const bool stage_feedback = feedback && feedback->pipelineStageCreationFeedbackCount;
      const int64_t stage_start = stage_feedback ? os_time_get_nano() : 0;
      bool app_hit = false;
      struct nir_spirv_specialization *spec = NULL;
      if (ci->stage.pSpecializationInfo && ci->stage.pSpecializationInfo->mapEntryCount) {
         spec = vk_spec_info_to_nir_spirv(ci->stage.pSpecializationInfo);
         if (!spec) {
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
      }
      if (cache) {
         loonggpu_compute_pipeline_key(key, spirv, spirv_size, &layout_key, ci->stage.pName, spec,
                                       robust, robust_image, &descriptors);
         cached_object = vk_pipeline_cache_lookup_object(cache, key, sizeof(key),
                                                          &loonggpu_compute_cache_ops,
                                                          &app_hit);
         if (getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: compute pipeline cache %s\n",
                    cached_object ? "hit" : "miss");
      }
      struct loonggpu_cached_compute *cached;
      if (!cached_object) {
         app_hit = false;
         if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) {
            vtn_free_specialization(spec);
            result = VK_PIPELINE_COMPILE_REQUIRED;
            goto fail;
         }
         cached = calloc(1, sizeof(*cached));
         if (!cached) {
            vtn_free_specialization(spec);
            result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
            goto fail;
         }
         memcpy(cached->key, key, sizeof(key));
         vk_pipeline_cache_object_init(&device->vk, &cached->base,
                                       &loonggpu_compute_cache_ops, cached->key, sizeof(key));
         struct loonggpu_compile_result compiled = loonggpu_compute_shader_compile(
            spirv, spirv_size / sizeof(uint32_t), ci->stage.pName, spec,
            robust, robust_image, &descriptors, &cached->shader);
         result = compiled.status == LCO_SUCCESS ? loonggpu_compute_program_upload(device, cached) :
                  loonggpu_compile_error(compiled);
         if (result != VK_SUCCESS) {
            vtn_free_specialization(spec);
            vk_pipeline_cache_object_unref(&device->vk, &cached->base);
            result = vk_error(device, result);
            goto fail;
         }
         cached_object = cache ? vk_pipeline_cache_add_object(cache, &cached->base) :
                                 &cached->base;
      }
      vtn_free_specialization(spec);
      cached = container_of(cached_object, struct loonggpu_cached_compute, base);

      VkPipelineCreationFeedback compute_feedback = {0};
      if (stage_feedback)
         compute_feedback = loonggpu_creation_feedback(stage_start, app_hit);

      pipeline = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline),
                            8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline) {
         vk_pipeline_cache_object_unref(&device->vk, cached_object);
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);
      pipeline->layout_key = layout_key;
      memcpy(pipeline->local_size, cached->shader.local_size, sizeof(pipeline->local_size));
      pipeline->api_workgroup_invocations = cached->shader.api_workgroup_invocations;
      pipeline->sampled_slots = cached->shader.sampled_slots;
      pipeline->program = cached_object;
      pipeline->compute = cached->program;
      if (feedback) {
         *feedback->pPipelineCreationFeedback = loonggpu_creation_feedback(start, app_hit);
         if (stage_feedback)
            feedback->pPipelineStageCreationFeedbacks[0] = compute_feedback;
      }
      pPipelines[i] = loonggpu_pipeline_to_handle(pipeline);
      continue;

fail:
      batch_result = result;
      stopped = flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT;
   }

   return batch_result;
}

/* The graphics stages are linked together. Both the CPU binaries used to build
 * draw state and their resident programs share the cache object's lifetime. */
struct loonggpu_graphics_program {
   struct vk_pipeline_cache_object base;
   blake3_hash key;
   struct loonggpu_xfb_layout xfb;
   struct loonggpu_shader_binary binaries[11 + LOONGGPU_FS_VARIANT_COUNT];
   struct loonggpu_vk_compute_pipeline *stages[11 + LOONGGPU_FS_VARIANT_COUNT];
};

static void
loonggpu_graphics_program_destroy(struct vk_device *vk,
                                  struct vk_pipeline_cache_object *object)
{
   struct loonggpu_device *device = container_of(vk, struct loonggpu_device, vk);
   struct loonggpu_graphics_program *program =
      container_of(object, struct loonggpu_graphics_program, base);
   for (unsigned i = 0; i < ARRAY_SIZE(program->stages); ++i) {
      loonggpu_vk_compute_pipeline_destroy(device->core, program->stages[i]);
      free(program->binaries[i].code);
   }
   free(program);
}

static const struct vk_pipeline_cache_object_ops loonggpu_graphics_cache_ops = {
   .destroy = loonggpu_graphics_program_destroy,
};

static VkResult
loonggpu_get_graphics_program(struct loonggpu_device *device,
                              struct vk_pipeline_cache *cache,
                              VkPipelineCreateFlags2 flags,
                              struct loonggpu_pipeline *pipeline,
                              const struct loonggpu_graphics_stage shaders[3],
                              const VkFormat *color_formats, uint32_t color_count,
                              const VkPipelineMultisampleStateCreateInfo *multisample,
                              bool force_depth_coverage,
                              const struct loonggpu_shader_layout *descriptors,
                              const uint32_t divisors[LOONGGPU_ATTRIBUTE_SLOTS],
                              uint32_t zero_stride_mask, VkPrimitiveTopology input_topology,
                              struct loonggpu_graphics_program **out, bool *app_hit)
{
   const enum mesa_prim topology = vk_topology_to_mesa(input_topology);
   const bool robust = device->vk.enabled_features.robustBufferAccess;
   const bool robust_image = device->vk.enabled_features.robustImageAccess;
   /* Build the variants that any draw using this pipeline may need. */
   const bool depth = pipeline->dynamic_depth_test || pipeline->depth_test_enable;
   const bool bounds = device->vk.enabled_features.depthBounds &&
                       (pipeline->dynamic_depth_bounds_test || pipeline->depth_bounds_test_enable);
   const bool capture_depth = multisample && (bounds || (depth && device->vk.enabled_extensions.EXT_depth_range_unrestricted));
   const bool write = pipeline->dynamic_depth_write || pipeline->depth_write_enable;
   const bool compare = pipeline->dynamic_depth_compare || pipeline->depth_compare_op != VK_COMPARE_OP_ALWAYS;
   const bool bounds_off = pipeline->dynamic_depth_bounds_test || !pipeline->depth_bounds_test_enable;
   const bool tested_depth = depth && bounds_off && (write || compare) &&
                             (pipeline->dynamic_stencil_test || !pipeline->stencil_test_enable);
   const bool tested_stencil = bounds_off && (pipeline->dynamic_stencil_test || pipeline->stencil_test_enable);
   enum loonggpu_depth_query_mode depth_query = LOONGGPU_DEPTH_QUERY_NONE;
   if (tested_stencil || (tested_depth && write && compare))
      depth_query = LOONGGPU_DEPTH_QUERY_SPLIT;
   else if (tested_depth)
      depth_query = LOONGGPU_DEPTH_QUERY_COUNT;

   const bool pipeline_statistics = device->vk.enabled_features.pipelineStatisticsQuery;
   const bool sample_pass = depth_query != LOONGGPU_DEPTH_QUERY_NONE && !pipeline->logic_float_targets;
   blake3_hash key = {0};
   *app_hit = false;
   if (cache) {
      struct mesa_blake3 hash;
      _mesa_blake3_init(&hash);
      const uint32_t fields[] = {
         color_count, pipeline->rasterizer_discard, pipeline->depth_clip_disable,
         force_depth_coverage, pipeline->reads_sample_mask, depth_query, sample_pass, pipeline_statistics, topology, robust, robust_image, descriptors->sampler_minmax, zero_stride_mask, pipeline->dynamic_vertex_stride,
         pipeline->negative_one_to_one, capture_depth, descriptors->sampler_anisotropy, descriptors->non_seamless_cube,
         shaders[1].primitive_depth_bias, shaders[1].signed_depth, shaders[1].point_polygons, shaders[1].fill_triangles, shaders[1].provoking_vertex_last,
         shaders[1].logic_float_targets, shaders[1].blend_float_targets,
         shaders[1].a2_src_factor, shaders[1].a2_dst_factor, shaders[1].dynamic_a2_factors,
         multisample ? multisample->rasterizationSamples : 0,
         multisample && multisample->alphaToCoverageEnable,
         multisample && multisample->alphaToOneEnable,
         multisample && multisample->sampleShadingEnable && multisample->minSampleShading > 0,
         multisample && multisample->sampleShadingEnable,
         multisample && multisample->pSampleMask ? multisample->pSampleMask[0] : UINT32_MAX,
      };
      _mesa_blake3_update(&hash, "graphics", sizeof("graphics"));
      _mesa_blake3_update(&hash, fields, sizeof(fields));
      if (color_count)
         _mesa_blake3_update(&hash, color_formats, color_count * sizeof(*color_formats));
      _mesa_blake3_update(&hash, divisors, LOONGGPU_ATTRIBUTE_SLOTS * sizeof(*divisors));
      _mesa_blake3_update(&hash, shaders[0].vertex_packed_formats, LOONGGPU_ATTRIBUTE_SLOTS);
      loonggpu_hash_compile_policy(&hash, &pipeline->layout_key);
      for (unsigned s = 0; s < 3; ++s) {
         const struct loonggpu_graphics_stage *stage = &shaders[s];
         _mesa_blake3_update(&hash, &stage->word_count, sizeof(stage->word_count));
         if (!stage->word_count)
            continue;
         _mesa_blake3_update(&hash, stage->spirv, stage->word_count * sizeof(uint32_t));
         _mesa_blake3_update(&hash, stage->entrypoint, strlen(stage->entrypoint) + 1);
         loonggpu_hash_specialization(&hash, stage->specialization);
      }
      _mesa_blake3_final(&hash, key);
      bool cache_hit;
      struct vk_pipeline_cache_object *hit = vk_pipeline_cache_lookup_object(
         cache, key, sizeof(key), &loonggpu_graphics_cache_ops, &cache_hit);
      if (hit) {
         *app_hit = cache_hit;
         *out = container_of(hit, struct loonggpu_graphics_program, base);
         return VK_SUCCESS;
      }
   }

   if (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT)
      return VK_PIPELINE_COMPILE_REQUIRED;

   struct loonggpu_graphics_program *program = calloc(1, sizeof(*program));
   if (!program)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   memcpy(program->key, key, sizeof(key));
   vk_pipeline_cache_object_init(&device->vk, &program->base, &loonggpu_graphics_cache_ops,
                                 program->key, sizeof(program->key));
   struct loonggpu_compile_result compiled = loonggpu_shader_link_compile(&shaders[0],
                                     &shaders[1],
                                     shaders[2].spirv ? &shaders[2] : NULL,
                                     color_formats, color_count, multisample,
                                     pipeline->rasterizer_discard, !pipeline->depth_clip_disable,
                                     force_depth_coverage, pipeline->reads_sample_mask, depth_query, topology, robust, robust_image, descriptors,
                                     divisors, LOONGGPU_ATTRIBUTE_SLOTS, zero_stride_mask,
                                     &program->binaries[0], &program->binaries[1],
                                     &program->binaries[4], &program->binaries[2],
                                     sample_pass ? &program->binaries[3] : NULL,
                                     pipeline_statistics ? &program->binaries[5] : NULL,
                                     pipeline_statistics ? &program->binaries[6] : NULL,
                                     pipeline_statistics ? &program->binaries[6 + LOONGGPU_FS_VARIANT_COUNT] : NULL,
                                     &program->binaries[7 + LOONGGPU_FS_VARIANT_COUNT],
                                     capture_depth ? &program->binaries[10 + LOONGGPU_FS_VARIANT_COUNT] : NULL,
                                     &program->xfb);
   if (compiled.status == LCO_SUCCESS && capture_depth && program->binaries[1].info.early_fragment_tests)
      compiled = loonggpu_compile_depth_only_fs(multisample->rasterizationSamples,
                                                multisample->pSampleMask ? multisample->pSampleMask[0] :
                                                BITFIELD_MASK(multisample->rasterizationSamples),
                                                &program->binaries[9 + LOONGGPU_FS_VARIANT_COUNT]);
   if (compiled.status != LCO_SUCCESS) {
      vk_pipeline_cache_object_unref(&device->vk, &program->base);
      return loonggpu_compile_error(compiled);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(program->stages); ++i) {
      const struct loonggpu_shader_binary *binary = &program->binaries[i];
      if (!binary->code)
         continue;
      VkResult result = loonggpu_vk_shader_program_create(
         device->core, binary->code, binary->code_size,
         (uint8_t *)binary->code + binary->code_size, binary->constant_size,
         &program->stages[i]);
      if (result != VK_SUCCESS) {
         vk_pipeline_cache_object_unref(&device->vk, &program->base);
         return result;
      }
   }
   if (cache) {
      struct vk_pipeline_cache_object *inserted =
         vk_pipeline_cache_add_object(cache, &program->base);
      program = container_of(inserted, struct loonggpu_graphics_program, base);
   }
   *out = program;
   return VK_SUCCESS;
}

static struct loonggpu_geometry_stage
loonggpu_program_geometry(const struct loonggpu_graphics_program *program)
{
   const struct loonggpu_shader_binary *gs = &program->binaries[4];
   const unsigned capture = 6 + LOONGGPU_FS_VARIANT_COUNT;
   const struct loonggpu_shader_binary *clip = &program->binaries[capture];
   const struct loonggpu_shader_binary *save = &program->binaries[capture + 1];
   const struct loonggpu_shader_binary *vs = &program->binaries[capture + 2];
   return (struct loonggpu_geometry_stage) {
      .strip_stride = gs->strip_stride, .strip_vertices = gs->strip_vertices,
      .xfb = program->xfb.buffers_written ? &program->xfb : NULL,
      .clip_layout = gs->clip_layout.vertices ? &gs->clip_layout : NULL,
      .strip_capture = program->stages[capture + 1],
      .strip_capture_binary = { .code = save->code, .code_size = save->code_size, .info = save->info },
      .strip_vs = program->stages[capture + 2],
      .strip_vs_binary = { .code = vs->code, .code_size = vs->code_size, .info = vs->info },
      .shader = program->stages[4],
      .broadcast_flat_outputs = gs->broadcast_flat_outputs,
      .clip_shader = program->stages[capture],
      .clip_binary = { .code = clip->code, .code_size = clip->code_size, .info = clip->info },
      .binary = { .code = gs->code, .code_size = gs->code_size, .info = gs->info },
   };
}

static VkPrimitiveTopology
loonggpu_alternate_input_topology(VkPrimitiveTopology topology)
{
   switch (topology) {
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY:
   case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   default:
      return topology;
   }
}

static void
loonggpu_install_graphics_program(struct loonggpu_pipeline *pipeline,
                                  struct loonggpu_graphics_program *program)
{
   pipeline->vs = program->stages[0];
   pipeline->fs = program->stages[1];
   const unsigned depth_only = 9 + LOONGGPU_FS_VARIANT_COUNT;
   pipeline->depth_only_fs = program->stages[depth_only];
   pipeline->depth_only_binary = (struct lco_binary) {
      .code = program->binaries[depth_only].code,
      .code_size = program->binaries[depth_only].code_size,
      .info = program->binaries[depth_only].info,
   };
   const unsigned outline = depth_only + 1;
   pipeline->outline_fs = program->stages[outline];
   pipeline->outline_binary = (struct lco_binary){
      .code = program->binaries[outline].code, .code_size = program->binaries[outline].code_size,
      .info = program->binaries[outline].info,
   };
   pipeline->geometry = loonggpu_program_geometry(program);
   pipeline->api_gs_invocations = program->binaries[4].api_gs_invocations;
   pipeline->sample_fs = program->stages[3];
   pipeline->sample_fs_binary = (struct lco_binary) {
      .code = program->binaries[3].code,
      .code_size = program->binaries[3].code_size,
      .info = program->binaries[3].info,
   };
   for (unsigned v = 0; v < LOONGGPU_FS_VARIANT_COUNT; v++) {
      const struct loonggpu_shader_binary *binary = &program->binaries[6 + v];
      pipeline->counted_fs[v] = program->stages[6 + v];
      pipeline->counted_fs_binary[v] = (struct lco_binary){
         .code = binary->code, .code_size = binary->code_size, .info = binary->info,
      };
   }
   pipeline->query_vs = program->stages[5];
   pipeline->query_vs_binary = (struct lco_binary) {
      .code = program->binaries[5].code,
      .code_size = program->binaries[5].code_size,
      .info = program->binaries[5].info,
   };
   pipeline->query_fs = program->stages[2];
   pipeline->query_fs_binary = (struct lco_binary) {
      .code = program->binaries[2].code,
      .code_size = program->binaries[2].code_size,
      .info = program->binaries[2].info,
   };
   const struct loonggpu_shader_binary *vs_binary = &program->binaries[0];
   const struct loonggpu_shader_binary *fs_binary = &program->binaries[1];
   pipeline->vs_info = vs_binary->info;
   pipeline->fs_info = fs_binary->info;
   pipeline->dual_source_color = fs_binary->dual_source_color;
   pipeline->storage_depth_export = fs_binary->storage_depth_export;
   pipeline->sample_shading = fs_binary->sample_shading;
   pipeline->rounded_blend_alpha = fs_binary->rounded_blend_alpha;
   pipeline->vs_binary = (struct lco_binary) {
      .code = vs_binary->code,
      .code_size = vs_binary->code_size,
      .info = vs_binary->info,
   };
   pipeline->fs_binary = (struct lco_binary) {
      .code = fs_binary->code,
      .code_size = fs_binary->code_size,
      .info = fs_binary->info,
   };
}

/* Clone the create state before installing either compiled program. */
static struct loonggpu_pipeline *
loonggpu_alloc_graphics_variant(struct loonggpu_device *device, const VkAllocationCallbacks *alloc,
                                const struct loonggpu_pipeline *src)
{
   struct loonggpu_pipeline *variant = vk_alloc2(&device->vk.alloc, alloc, sizeof(*variant), 8,
                                                  VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (variant) {
      assert(!src->program && !src->alternate_program);
      *variant = *src;
      vk_object_base_init(&device->vk, &variant->base, VK_OBJECT_TYPE_PIPELINE);
      memset(variant->program_variants, 0, sizeof(variant->program_variants));
      memset(variant->point_variants, 0, sizeof(variant->point_variants));
      memset(variant->color_variants, 0, sizeof(variant->color_variants));
   }
   return variant;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyPipeline(VkDevice _device, VkPipeline _pipeline,
                         const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_pipeline, pipeline, _pipeline);

   if (!pipeline)
      return;

   for (unsigned i = 1; i < ARRAY_SIZE(pipeline->program_variants); i++) {
      if (pipeline->program_variants[i])
         loonggpu_DestroyPipeline(_device, loonggpu_pipeline_to_handle(pipeline->program_variants[i]), pAllocator);
   }
   for (unsigned i = 1; i < ARRAY_SIZE(pipeline->color_variants); i++) {
      if (pipeline->color_variants[i])
         loonggpu_DestroyPipeline(_device, loonggpu_pipeline_to_handle(pipeline->color_variants[i]), pAllocator);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(pipeline->point_variants); i++)
      loonggpu_DestroyPipeline(_device, loonggpu_pipeline_to_handle(pipeline->point_variants[i]), pAllocator);
   if (pipeline->alternate_program)
      vk_pipeline_cache_object_unref(&device->vk, pipeline->alternate_program);
   if (pipeline->program)
      vk_pipeline_cache_object_unref(&device->vk, pipeline->program);
   vk_object_base_finish(&pipeline->base);
   vk_free2(&device->vk.alloc, pAllocator, pipeline);
}

static VkResult
loonggpu_link_graphics_variants(struct loonggpu_device *device, struct vk_pipeline_cache *cache,
                                const VkAllocationCallbacks *pAllocator, VkPipelineCreateFlags2 flags,
                                struct loonggpu_pipeline *pipeline, struct loonggpu_graphics_stage shaders[3],
                                const VkFormat *color_formats, uint32_t color_count,
                                const VkPipelineMultisampleStateCreateInfo *multisample, bool force_depth_coverage,
                                const struct loonggpu_shader_layout *descriptors,
                                const uint32_t *vertex_divisors, uint32_t vertex_zero_stride_mask,
                                bool *app_hit)
{
   const bool round_blend_alpha = shaders[1].spirv && color_count == 1 &&
      (color_formats[0] == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
       color_formats[0] == VK_FORMAT_A2B10G10R10_UNORM_PACK32) &&
      !(multisample && (multisample->alphaToCoverageEnable || multisample->alphaToOneEnable)) &&
      (pipeline->blend_enables & 1) && (pipeline->blend_color_mask[0] & VK_COLOR_COMPONENT_A_BIT) &&
      (pipeline->dynamic_blend_equation || loonggpu_can_round_blend_alpha(&pipeline->blend_rt[0]));
   pipeline->dynamic_a2_equation = round_blend_alpha && pipeline->dynamic_blend_equation;
   /* Only attachment enables that alter fragment exports need their own
    * program. The remaining enables go straight to the blend unit. */
   const uint8_t wide_targets = pipeline->blend_float_targets;
   if (shaders[1].spirv && pipeline->dynamic_blend_enable) {
      pipeline->blend_variant_mask = wide_targets | (round_blend_alpha ? 1 : 0);
      pipeline->blend_float_targets = 0;
   }
   if (pipeline->dynamic_a2_equation)
      pipeline->blend_variant_mask |= 1;
   if (shaders[1].spirv && pipeline->dynamic_logic_op_enable &&
       (pipeline->logic_float_targets ||
        (!pipeline->dynamic_blend_enable && (wide_targets || (round_blend_alpha && !pipeline->dynamic_a2_equation))))) {
      struct loonggpu_pipeline *logic = loonggpu_alloc_graphics_variant(device, pAllocator, pipeline);
      if (!logic)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      logic->blend_float_targets = 0;
      pipeline->color_variants[LOONGGPU_LOGIC_VARIANT] = logic;
      pipeline->logic_float_targets = 0;
   }
   for (unsigned mask = 1; mask <= pipeline->blend_variant_mask; mask++) {
      if (mask & ~pipeline->blend_variant_mask)
         continue;
      struct loonggpu_pipeline *blend = loonggpu_alloc_graphics_variant(device, pAllocator, pipeline);
      if (!blend)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      blend->blend_float_targets = mask & wide_targets;
      pipeline->color_variants[mask] = blend;
   }
   /* Fill and line share their linked program. Point polygons can change
    * the VS/GS interface, the fragment inputs and the query variants. */
   VkResult result = VK_SUCCESS;
   for (unsigned i = 0; i < ARRAY_SIZE(pipeline->color_variants) && result == VK_SUCCESS; i++) {
      struct loonggpu_pipeline *color = i ? pipeline->color_variants[i] : pipeline;
      if (!color)
         continue;
      const bool round_alpha = round_blend_alpha &&
         ((pipeline->dynamic_blend_enable || pipeline->dynamic_a2_equation) ? i == 1 : i == 0);
      shaders[1].logic_float_targets = color->logic_float_targets;
      shaders[1].blend_float_targets = color->blend_float_targets;
      shaders[1].dynamic_a2_factors = round_alpha && pipeline->dynamic_blend_equation;
      const bool static_a2 = round_alpha && !pipeline->dynamic_blend_equation;
      shaders[1].a2_src_factor = static_a2 ? util_blendfactor_to_alpha(color->blend_rt[0].alpha_source_factor) : 0;
      shaders[1].a2_dst_factor = static_a2 ? util_blendfactor_to_alpha(color->blend_rt[0].alpha_destination_factor) : 0;
      const bool static_points = !pipeline->dynamic_polygon_mode && pipeline->fill_mode == LG200_FILL_MODE_POINT;
      for (unsigned p = 0; p <= ARRAY_SIZE(color->point_variants) && result == VK_SUCCESS; p++) {
         struct loonggpu_pipeline *variant = p ? color->point_variants[p - 1] : color;
         if (!variant)
            continue;
         shaders[1].point_polygons = p || static_points;
         shaders[1].fill_triangles = !pipeline->dynamic_polygon_mode && pipeline->fill_mode == LG200_FILL_MODE_FILL;
         shaders[1].provoking_vertex_last = shaders[1].point_polygons && variant->provoking_vertex_last;
         struct loonggpu_graphics_program *program;
         bool hit;
         result = loonggpu_get_graphics_program(
            device, cache, flags, variant, shaders,
            color_formats, color_count, multisample, force_depth_coverage,
            descriptors, vertex_divisors, vertex_zero_stride_mask, pipeline->topology, &program, &hit);
         if (result != VK_SUCCESS)
            break;
         *app_hit &= hit;
         const bool outputs_triangles = program->stages[4] ?
            program->binaries[4].info.gs_output_primitive == MESA_PRIM_TRIANGLE_STRIP :
            u_reduced_prim(vk_topology_to_mesa(pipeline->topology)) == MESA_PRIM_TRIANGLES;
         if (variant == color && (pipeline->dynamic_polygon_mode || static_points) &&
             !pipeline->rasterizer_discard && (program->binaries[1].info.uses_flat_input ||
             (pipeline->dynamic_polygon_mode && outputs_triangles))) {
            for (unsigned last = 0; last < ARRAY_SIZE(color->point_variants); last++) {
               /* A static point pipeline already owns its default order. */
               if ((static_points && last == color->provoking_vertex_last) ||
                   (!color->dynamic_provoking_vertex && last != color->provoking_vertex_last))
                  continue;
               struct loonggpu_pipeline *point = loonggpu_alloc_graphics_variant(device, pAllocator, color);
               if (!point) {
                  result = VK_ERROR_OUT_OF_HOST_MEMORY;
                  break;
               }
               point->provoking_vertex_last = last;
               color->point_variants[last] = point;
            }
         }
         if (result != VK_SUCCESS) {
            vk_pipeline_cache_object_unref(&device->vk, &program->base);
            break;
         }
         variant->program = &program->base;
         VkPrimitiveTopology alternate = loonggpu_alternate_input_topology(pipeline->topology);
         if (pipeline->dynamic_topology && !shaders[2].spirv && program->stages[4] &&
             alternate != pipeline->topology) {
            struct loonggpu_graphics_program *adjacent;
            result = loonggpu_get_graphics_program(
               device, cache, flags, variant, shaders,
               color_formats, color_count, multisample, force_depth_coverage,
               descriptors, vertex_divisors, vertex_zero_stride_mask, alternate, &adjacent, &hit);
            if (result != VK_SUCCESS)
               break;
            *app_hit &= hit;
            variant->alternate_geometry = loonggpu_program_geometry(adjacent);
            variant->alternate_program = &adjacent->base;
         }
         variant->static_sample_mask = multisample && multisample->pSampleMask ?
            multisample->pSampleMask[0] : UINT32_MAX;
         loonggpu_install_graphics_program(variant, program);
      }
   }
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateGraphicsPipelines(VkDevice _device, VkPipelineCache pipelineCache,
                                 uint32_t createInfoCount,
                                 const VkGraphicsPipelineCreateInfo *pCreateInfos,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VkResult batch_result = VK_SUCCESS;
   bool stopped = false;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];
      const VkPipelineCreationFeedbackCreateInfo *feedback = loonggpu_init_feedback(ci->pNext);
      pPipelines[i] = VK_NULL_HANDLE;
      if (stopped)
         continue;
      const int64_t start = feedback ? os_time_get_nano() : 0;
      const VkPipelineCreateFlags2 flags = vk_graphics_pipeline_create_flags(ci);
      struct loonggpu_pipeline *pipeline = NULL;
      VkResult result;

      if (ci->renderPass == VK_NULL_HANDLE) {
         if (!device->vk.enabled_features.dynamicRendering) {
            result = vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                               "render pass null requires dynamic rendering");
            goto fail;
         }

         bool have_rendering_info = false;
         vk_foreach_struct_const(ext, ci->pNext) {
            if (ext->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
               const VkPipelineRenderingCreateInfo *rendering =
                  (const VkPipelineRenderingCreateInfo *)ext;

               have_rendering_info = true;
               if (rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED &&
                   !loonggpu_format_depth_info(rendering->depthAttachmentFormat,
                                               &(uint8_t){ 0 }, &(uint32_t){ 0 })) {
                  result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                     "depth attachment format %u has no hardware encoding",
                                     rendering->depthAttachmentFormat);
                  goto fail;
               }
               if (rendering->stencilAttachmentFormat != VK_FORMAT_UNDEFINED &&
                   !loonggpu_format_depth_info(rendering->stencilAttachmentFormat,
                                               &(uint8_t){ 0 }, &(uint32_t){ 0 })) {
                  result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                     "stencil attachment format %u has no hardware encoding",
                                     rendering->stencilAttachmentFormat);
                  goto fail;
               }
            }
         }
         if (!have_rendering_info) {
            result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                               "render pass null requires VkPipelineRenderingCreateInfo");
            goto fail;
         }
      }

      const VkPipelineRenderingCreateInfo *rendering = vk_get_pipeline_rendering_create_info(ci);
      const uint32_t color_count = rendering ? rendering->colorAttachmentCount : 0;
      if (color_count > LOONGGPU_MAX_COLOR_ATTACHMENTS) {
         result = vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
         goto fail;
      }
      const VkFormat *color_formats = color_count ? rendering->pColorAttachmentFormats : NULL;

      /* The layout is a required handle; dereferencing a null one used to
       * crash before the pipeline could be rejected. */
      if (ci->layout == VK_NULL_HANDLE) {
         result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                            "graphics pipeline requires a pipeline layout");
         goto fail;
      }

      pipeline = vk_zalloc2(&device->vk.alloc, pAllocator, sizeof(*pipeline),
                            8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline) {
         result = vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }

      vk_object_base_init(&device->vk, &pipeline->base, VK_OBJECT_TYPE_PIPELINE);
      pipeline->is_graphics = true;
      pipeline->view_index_from_device_index = flags & VK_PIPELINE_CREATE_VIEW_INDEX_FROM_DEVICE_INDEX_BIT;
      pipeline->layout_key = loonggpu_pipeline_layout_from_handle(ci->layout)->key;
      pipeline->uses_render_pass = ci->renderPass != VK_NULL_HANDLE;
      if (pipeline->uses_render_pass)
         pipeline->subpass = ci->subpass;

      pipeline->topology = ci->pInputAssemblyState ?
         ci->pInputAssemblyState->topology : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      /* Patch lists need a tessellation evaluation stage before the
       * passthrough GS can determine its input primitive. */
      if (pipeline->topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST) {
         result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
         goto fail;
      }
      pipeline->primitive_restart = ci->pInputAssemblyState &&
         ci->pInputAssemblyState->primitiveRestartEnable;
      pipeline->line_width = 1.0f;
      if (ci->pRasterizationState) {
         const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT *provoking =
            vk_find_struct_const(ci->pRasterizationState->pNext,
                                 PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT);
         pipeline->provoking_vertex_last = provoking &&
            provoking->provokingVertexMode == VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;
         /* Vulkan framebuffer winding is opposite to the hardware's
          * lower-left convention. */
         pipeline->front_ccw = ci->pRasterizationState->frontFace == VK_FRONT_FACE_CLOCKWISE;
         pipeline->cull_mode = ci->pRasterizationState->cullMode;
         pipeline->depth_clamp_enable = ci->pRasterizationState->depthClampEnable;
         pipeline->depth_bias_enable = ci->pRasterizationState->depthBiasEnable;
         pipeline->depth_bias_constant_factor = ci->pRasterizationState->depthBiasConstantFactor;
         pipeline->depth_bias_clamp = ci->pRasterizationState->depthBiasClamp;
         pipeline->depth_bias_slope_factor = ci->pRasterizationState->depthBiasSlopeFactor;
         pipeline->line_width = ci->pRasterizationState->lineWidth;
         pipeline->fill_mode = loonggpu_polygon_mode(ci->pRasterizationState->polygonMode);
      }

      if (ci->pDynamicState &&
          ci->pDynamicState->pDynamicStates) {
         for (uint32_t s = 0; s < ci->pDynamicState->dynamicStateCount; s++) {
            const VkDynamicState state = ci->pDynamicState->pDynamicStates[s];
            if (state == VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE)
               pipeline->dynamic_primitive_restart = true;
            if (state == VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE)
               pipeline->dynamic_rasterizer_discard = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE)
               pipeline->dynamic_depth_bias_enable = true;
            if (state == VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY)
               pipeline->dynamic_topology = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE)
               pipeline->dynamic_depth_test = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE)
               pipeline->dynamic_depth_write = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_COMPARE_OP)
               pipeline->dynamic_depth_compare = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_BOUNDS)
               pipeline->dynamic_depth_bounds = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE)
               pipeline->dynamic_depth_bounds_test = true;
            if (state == VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE)
               pipeline->dynamic_stencil_test = true;
            if (state == VK_DYNAMIC_STATE_STENCIL_OP)
               pipeline->dynamic_stencil_op = true;
            if (state == VK_DYNAMIC_STATE_FRONT_FACE)
               pipeline->dynamic_front_face = true;
            if (state == VK_DYNAMIC_STATE_CULL_MODE)
               pipeline->dynamic_cull_mode = true;
            if (state == VK_DYNAMIC_STATE_VIEWPORT || state == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
               pipeline->dynamic_viewport = true;
            if (state == VK_DYNAMIC_STATE_SCISSOR || state == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
               pipeline->dynamic_scissor = true;
            if (state == VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE)
               pipeline->dynamic_vertex_stride = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT)
               pipeline->dynamic_program_mask |= LOONGGPU_NEGATIVE_ONE_TO_ONE;
            if (state == VK_DYNAMIC_STATE_LINE_WIDTH)
               pipeline->dynamic_line_width = true;
            if (state == VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT) {
               pipeline->dynamic_provoking_vertex = true;
               pipeline->provoking_vertex_last = false;
            }
            if (state == VK_DYNAMIC_STATE_POLYGON_MODE_EXT)
               pipeline->dynamic_polygon_mode = true;
            if (state == VK_DYNAMIC_STATE_SAMPLE_MASK_EXT)
               pipeline->dynamic_program_mask |= LOONGGPU_PARTIAL_SAMPLE_MASK;
            if (state == VK_DYNAMIC_STATE_RASTERIZATION_SAMPLES_EXT)
               pipeline->dynamic_program_mask |= LOONGGPU_FOUR_SAMPLES;
            if (state == VK_DYNAMIC_STATE_DEPTH_CLAMP_RANGE_EXT)
               pipeline->dynamic_depth_clamp_range = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT)
               pipeline->dynamic_depth_clamp = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_CLIP_ENABLE_EXT)
               pipeline->dynamic_depth_clip = true;
            if (state == VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT)
               pipeline->dynamic_program_mask |= LOONGGPU_ALPHA_TO_COVERAGE;
            if (state == VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT)
               pipeline->dynamic_program_mask |= LOONGGPU_ALPHA_TO_ONE;
            if (state == VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT)
               pipeline->dynamic_logic_op_enable = true;
            if (state == VK_DYNAMIC_STATE_LOGIC_OP_EXT)
               pipeline->dynamic_logic_op = true;
            if (state == VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT)
               pipeline->dynamic_blend_equation = true;
            if (state == VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT)
               pipeline->dynamic_blend_enable = true;
            if (state == VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT)
               pipeline->dynamic_color_write_mask = true;
            if (state == VK_DYNAMIC_STATE_COLOR_WRITE_ENABLE_EXT)
               pipeline->dynamic_color_write_enable = true;
            if (state == VK_DYNAMIC_STATE_BLEND_CONSTANTS)
               pipeline->dynamic_blend_constants = true;
            if (state == VK_DYNAMIC_STATE_DEPTH_BIAS)
               pipeline->dynamic_depth_bias = true;
            if (state == VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK)
               pipeline->dynamic_stencil_compare_mask = true;
            if (state == VK_DYNAMIC_STATE_STENCIL_WRITE_MASK)
               pipeline->dynamic_stencil_write_mask = true;
            if (state == VK_DYNAMIC_STATE_STENCIL_REFERENCE)
               pipeline->dynamic_stencil_reference = true;
         }
      }

      const VkPipelineRasterizationDepthClipStateCreateInfoEXT *clip_state =
         ci->pRasterizationState ? vk_find_struct_const(ci->pRasterizationState->pNext,
            PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) : NULL;
      /* With no explicit clip state, each draw clips iff clamping is off. */
      pipeline->depth_clip_disable = clip_state ? !clip_state->depthClipEnable : pipeline->depth_clamp_enable;
      if (pipeline->dynamic_depth_clip || (!clip_state && pipeline->dynamic_depth_clamp))
         pipeline->dynamic_program_mask |= LOONGGPU_DEPTH_CLIP_DISABLE;

      /* Keep the fragment stage and its fixed-function state whenever a
       * draw can enable rasterization. */
      pipeline->rasterizer_discard = !pipeline->dynamic_rasterizer_discard &&
         ci->pRasterizationState && ci->pRasterizationState->rasterizerDiscardEnable;
      const VkPipelineMultisampleStateCreateInfo *multisample =
         pipeline->rasterizer_discard ? NULL : ci->pMultisampleState;
      const VkPipelineMultisampleStateCreateInfo default_ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      if (!multisample && !pipeline->rasterizer_discard &&
          (pipeline->dynamic_program_mask & LOONGGPU_FOUR_SAMPLES))
         multisample = &default_ms;
      pipeline->samples = multisample ? multisample->rasterizationSamples :
                                        VK_SAMPLE_COUNT_1_BIT;

      if (!pipeline->rasterizer_discard && ci->pViewportState) {
         if (ci->pViewportState->viewportCount > 1 ||
             ci->pViewportState->scissorCount > 1) {
            result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                               "more than one viewport/scissor is not implemented");
            goto fail;
         }
         if (ci->pViewportState->viewportCount && !pipeline->dynamic_viewport) {
            if (!ci->pViewportState->pViewports) {
               result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                  "viewport count without viewports");
               goto fail;
            }
            pipeline->static_viewport = ci->pViewportState->pViewports[0];
            pipeline->has_static_viewport = true;
         }
         if (ci->pViewportState->scissorCount && !pipeline->dynamic_scissor) {
            if (!ci->pViewportState->pScissors) {
               result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                  "scissor count without scissors");
               goto fail;
            }
            pipeline->static_scissor = ci->pViewportState->pScissors[0];
            pipeline->has_static_scissor = true;
         }
      }

      if (!pipeline->rasterizer_discard && ci->pDepthStencilState) {
         const VkPipelineDepthStencilStateCreateInfo *ds =
            ci->pDepthStencilState;

         pipeline->depth_test_enable = ds->depthTestEnable;
         pipeline->depth_write_enable = ds->depthWriteEnable;
         pipeline->stencil_test_enable = ds->stencilTestEnable;
         pipeline->stencil_front.op.fail = ds->front.failOp;
         pipeline->stencil_front.op.pass = ds->front.passOp;
         pipeline->stencil_front.op.depth_fail = ds->front.depthFailOp;
         pipeline->stencil_front.op.compare = ds->front.compareOp;
         pipeline->stencil_front.compare_mask = ds->front.compareMask;
         pipeline->stencil_front.write_mask = ds->front.writeMask;
         pipeline->stencil_front.reference = ds->front.reference;
         pipeline->stencil_back.op.fail = ds->back.failOp;
         pipeline->stencil_back.op.pass = ds->back.passOp;
         pipeline->stencil_back.op.depth_fail = ds->back.depthFailOp;
         pipeline->stencil_back.op.compare = ds->back.compareOp;
         pipeline->stencil_back.compare_mask = ds->back.compareMask;
         pipeline->stencil_back.write_mask = ds->back.writeMask;
         pipeline->stencil_back.reference = ds->back.reference;
         pipeline->depth_compare_op = ds->depthCompareOp;
         pipeline->depth_bounds_test_enable = ds->depthBoundsTestEnable;
         pipeline->depth_bounds_min = ds->minDepthBounds;
         pipeline->depth_bounds_max = ds->maxDepthBounds;
      }

      const bool dynamic_attachments = pipeline->dynamic_blend_enable && pipeline->dynamic_blend_equation &&
                                       pipeline->dynamic_color_write_mask;
      if (!pipeline->rasterizer_discard && (ci->pColorBlendState || dynamic_attachments)) {
         const VkPipelineColorBlendStateCreateInfo empty = {0};
         const VkPipelineColorBlendStateCreateInfo *cbs = ci->pColorBlendState ? ci->pColorBlendState : &empty;
         const unsigned attachment_count = dynamic_attachments ? color_count : cbs->attachmentCount;
         if (attachment_count > LOONG_MAX_RENDER_TARGETS) {
            result = vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                               "%u colour blend attachments exceed the "
                               "hardware's render targets", attachment_count);
            goto fail;
         }
         for (uint32_t r = 0; r < LOONG_MAX_RENDER_TARGETS; r++)
            pipeline->blend_color_mask[r] = 0xf;
         const VkPipelineColorWriteCreateInfoEXT *writes =
            vk_find_struct_const(cbs->pNext, PIPELINE_COLOR_WRITE_CREATE_INFO_EXT);
         pipeline->logic_op_enable = !pipeline->dynamic_logic_op_enable && cbs->logicOpEnable;
         const bool may_enable_logic = pipeline->dynamic_logic_op_enable || pipeline->logic_op_enable;
         pipeline->blend_rt_count = attachment_count;
         for (uint32_t r = 0; r < attachment_count; r++) {
            const VkPipelineColorBlendAttachmentState *att =
               dynamic_attachments ? NULL : &cbs->pAttachments[r];

            const bool may_blend = !pipeline->logic_op_enable &&
                                   (pipeline->dynamic_blend_enable || att->blendEnable);
            if (may_blend)
               pipeline->blend_enables |= BITFIELD_BIT(r);
            if (may_blend && r < color_count &&
                (color_formats[r] == VK_FORMAT_R16_SFLOAT ||
                 color_formats[r] == VK_FORMAT_R32_SFLOAT ||
                 color_formats[r] == VK_FORMAT_R32G32_SFLOAT ||
                 color_formats[r] == VK_FORMAT_B10G11R11_UFLOAT_PACK32))
               pipeline->blend_float_targets |= BITFIELD_BIT(r);
            if (may_blend && !pipeline->dynamic_blend_equation) {
               pipeline->blend_rt[r] = loonggpu_blend_equation((VkColorBlendEquationEXT) {
                  .colorBlendOp = att->colorBlendOp, .alphaBlendOp = att->alphaBlendOp,
                  .srcColorBlendFactor = att->srcColorBlendFactor, .dstColorBlendFactor = att->dstColorBlendFactor,
                  .srcAlphaBlendFactor = att->srcAlphaBlendFactor, .dstAlphaBlendFactor = att->dstAlphaBlendFactor,
               });
            }
            /* Compile for every component the draw can enable. */
            pipeline->blend_color_mask[r] = pipeline->dynamic_color_write_mask ? 0xf : att->colorWriteMask;
            if (!pipeline->dynamic_color_write_enable && writes && r < writes->attachmentCount &&
                !writes->pColorWriteEnables[r])
               pipeline->blend_color_mask[r] = 0;
         }
         if (may_enable_logic && !pipeline->dynamic_logic_op)
            pipeline->logic_op = cbs->logicOp;
         if (may_enable_logic && (pipeline->dynamic_logic_op ||
             (pipeline->logic_op != VK_LOGIC_OP_COPY && pipeline->logic_op != VK_LOGIC_OP_NO_OP))) {
            bool has_logic_target = false;
            for (unsigned r = 0; r < color_count; ++r) {
               VkFormat format = color_formats[r];
               if (format == VK_FORMAT_UNDEFINED || !pipeline->blend_color_mask[r])
                  continue;
               if (format == VK_FORMAT_R32_SFLOAT || format == VK_FORMAT_R32G32_SFLOAT ||
                   format == VK_FORMAT_R32G32B32A32_SFLOAT)
                  pipeline->logic_float_targets |= BITFIELD_BIT(r);
               has_logic_target |= !vk_format_is_float(format) && !vk_format_is_srgb(format);
            }
            if (!has_logic_target)
               pipeline->logic_float_targets = 0;
         }
         pipeline->blend_constants[0] = cbs->blendConstants[0];
         pipeline->blend_constants[1] = cbs->blendConstants[1];
         pipeline->blend_constants[2] = cbs->blendConstants[2];
         pipeline->blend_constants[3] = cbs->blendConstants[3];
      }

      if (ci->pVertexInputState) {
         const VkPipelineVertexInputStateCreateInfo *vi = ci->pVertexInputState;

         if (vi->vertexBindingDescriptionCount > ARRAY_SIZE(pipeline->vertex_bindings) ||
             vi->vertexAttributeDescriptionCount > ARRAY_SIZE(pipeline->attributes)) {
            result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                               "vertex input state exceeds the descriptor table");
            goto fail;
         }

         const VkPipelineVertexInputDivisorStateCreateInfo *divisor_state = NULL;

         vk_foreach_struct_const(ext, vi->pNext) {
            if (ext->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO)
               divisor_state =
                  (const VkPipelineVertexInputDivisorStateCreateInfo *)ext;
         }

         for (uint32_t b = 0; b < vi->vertexBindingDescriptionCount; b++) {
            const VkVertexInputBindingDescription *binding =
               &vi->pVertexBindingDescriptions[b];
            uint32_t divisor = 1;

            if (binding->binding >= LOONGGPU_VERTEX_BINDINGS) {
               result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                  "vertex binding %u exceeds the table",
                                  binding->binding);
               goto fail;
            }

            if (divisor_state) {
               for (uint32_t d = 0; d < divisor_state->vertexBindingDivisorCount;
                    d++) {
                  if (divisor_state->pVertexBindingDivisors[d].binding ==
                      binding->binding)
                     divisor =
                        divisor_state->pVertexBindingDivisors[d].divisor;
               }
            }

            pipeline->vertex_bindings[binding->binding].stride =
               binding->stride;
            pipeline->vertex_bindings[binding->binding].input_rate =
               binding->inputRate;
            pipeline->vertex_bindings[binding->binding].divisor = divisor;
         }
         pipeline->vertex_binding_count = vi->vertexBindingDescriptionCount;

         for (uint32_t a = 0; a < vi->vertexAttributeDescriptionCount; a++) {
            const VkVertexInputAttributeDescription *attr =
               &vi->pVertexAttributeDescriptions[a];

            struct loong_buffer_descriptor vertex_format;

            /*
             * Formats are validated here, not at draw time: a pipeline that
             * cannot encode its attributes must fail creation, or the draw
             * is dropped later with no Vulkan error anywhere.
             */
            if (!loong_vertex_buffer_descriptor(
                   vk_format_to_pipe_format(loonggpu_vertex_fetch_format(attr->format)),
                   &vertex_format) ||
                attr->binding >= LOONGGPU_VERTEX_BINDINGS ||
                attr->location >= LOONGGPU_ATTRIBUTE_SLOTS) {
               result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                                  "vertex attribute %u is out of range", a);
               goto fail;
            }
            pipeline->attributes[a] = *attr;
         }
         pipeline->attribute_count = vi->vertexAttributeDescriptionCount;
      }

      const VkPipelineShaderStageCreateInfo *vertex_stage = NULL;
      const VkPipelineShaderStageCreateInfo *fragment_stage = NULL;
      const VkPipelineShaderStageCreateInfo *geometry_stage = NULL;

      for (uint32_t s = 0; s < ci->stageCount; s++) {
         const VkPipelineShaderStageCreateInfo *stage = &ci->pStages[s];
         if (stage->stage == VK_SHADER_STAGE_VERTEX_BIT)
            vertex_stage = stage;
         else if (stage->stage == VK_SHADER_STAGE_GEOMETRY_BIT)
            geometry_stage = stage;
         else if (stage->stage == VK_SHADER_STAGE_FRAGMENT_BIT &&
                  !pipeline->rasterizer_discard)
            fragment_stage = stage;
         else if (stage->stage & (VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT)) {
            result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
            goto fail;
         }
      }

      if (geometry_stage && !device->vk.enabled_features.geometryShader) {
         result = vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
         goto fail;
      }
      if (!vertex_stage) {
         result = vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                            "a vertex stage is required");
         goto fail;
      }

      if (!fragment_stage) {
         pipeline->logic_float_targets = 0;
         pipeline->logic_op_enable = false;
         pipeline->blend_enables = 0;
         memset(pipeline->blend_color_mask, 0, sizeof(pipeline->blend_color_mask));
      }
      const struct loonggpu_shader_layout descriptors = loonggpu_shader_layout(device, ci->layout);
      uint32_t vertex_divisors[LOONGGPU_ATTRIBUTE_SLOTS] = {0};
      uint8_t vertex_packed_formats[LOONGGPU_ATTRIBUTE_SLOTS] = {0};
      uint32_t vertex_zero_stride_mask = 0;
      for (uint32_t a = 0; a < pipeline->attribute_count; ++a) {
         const VkVertexInputAttributeDescription *attr = &pipeline->attributes[a];
         const VkFormat fetch_format = loonggpu_vertex_fetch_format(attr->format);
         if (fetch_format == VK_FORMAT_R16_UINT &&
             vk_format_is_float(attr->format))
            vertex_packed_formats[attr->location] = LCO_VERTEX_INPUT_FLOAT16_R +
               vk_format_get_blocksize(attr->format) / 2 - 1;
         else if (fetch_format == VK_FORMAT_R32_UINT &&
                  attr->format != fetch_format)
            vertex_packed_formats[attr->location] = LCO_VERTEX_INPUT_64BIT_R +
               vk_format_get_blocksize(attr->format) / 8 - 1;
         else if (fetch_format != attr->format)
            vertex_packed_formats[attr->location] = vk_format_get_blocksize(fetch_format) == 1 ?
               LCO_VERTEX_INPUT_RGB8 : LCO_VERTEX_INPUT_RGB16;
         if (!pipeline->dynamic_vertex_stride && !pipeline->vertex_bindings[attr->binding].stride)
            vertex_zero_stride_mask |= BITFIELD_BIT(attr->location);
         if (pipeline->vertex_bindings[attr->binding].input_rate == VK_VERTEX_INPUT_RATE_INSTANCE) {
            vertex_divisors[attr->location] = pipeline->vertex_bindings[attr->binding].divisor;
            if (!vertex_divisors[attr->location])
               vertex_zero_stride_mask |= BITFIELD_BIT(attr->location);
         }
      }
      const bool force_single_sample_depth_coverage =
         !pipeline->rasterizer_discard && multisample &&
         rendering && rendering->depthAttachmentFormat != VK_FORMAT_UNDEFINED &&
         (pipeline->dynamic_depth_test || pipeline->depth_test_enable) &&
         (pipeline->dynamic_depth_write || pipeline->depth_write_enable) &&
         (pipeline->dynamic_depth_compare || pipeline->depth_compare_op == VK_COMPARE_OP_ALWAYS);
      const VkPipelineShaderStageCreateInfo *stages[] = {vertex_stage, fragment_stage, geometry_stage};
      struct loonggpu_graphics_stage shaders[ARRAY_SIZE(stages)] = {0};
      uint64_t compile_ns[ARRAY_SIZE(stages)] = {0};
      shaders[1].signed_depth = device->vk.enabled_extensions.EXT_depth_range_unrestricted &&
         rendering && vk_format_has_float_depth(rendering->depthAttachmentFormat) &&
         (pipeline->dynamic_depth_test || pipeline->depth_test_enable) &&
         (pipeline->dynamic_depth_compare || (pipeline->depth_compare_op != VK_COMPARE_OP_NEVER &&
                                              pipeline->depth_compare_op != VK_COMPARE_OP_ALWAYS));
      if (device->vk.enabled_features.depthBounds && rendering &&
          vk_format_has_depth(rendering->depthAttachmentFormat) &&
          (pipeline->dynamic_depth_bounds_test || pipeline->depth_bounds_test_enable))
         shaders[1].signed_depth = true;
      shaders[0].dynamic_vertex_stride = pipeline->dynamic_vertex_stride;
      shaders[0].vertex_packed_formats = vertex_packed_formats;
      if (!pipeline->rasterizer_discard && ci->pViewportState && !pipeline->dynamic_depth_clamp_range) {
         const VkPipelineViewportDepthClampControlCreateInfoEXT *clamp = vk_find_struct_const(
            ci->pViewportState->pNext, PIPELINE_VIEWPORT_DEPTH_CLAMP_CONTROL_CREATE_INFO_EXT);
         if (clamp && clamp->depthClampMode == VK_DEPTH_CLAMP_MODE_USER_DEFINED_RANGE_EXT) {
            pipeline->user_depth_clamp_range = true;
            pipeline->depth_clamp_range = *clamp->pDepthClampRange;
         }
      }
      if (!pipeline->rasterizer_discard && ci->pViewportState &&
          !(pipeline->dynamic_program_mask & LOONGGPU_NEGATIVE_ONE_TO_ONE)) {
         const VkPipelineViewportDepthClipControlCreateInfoEXT *clip = vk_find_struct_const(
            ci->pViewportState->pNext, PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT);
         pipeline->negative_one_to_one = clip && clip->negativeOneToOne;
      }
      result = VK_SUCCESS;

      for (unsigned s = 0; s < ARRAY_SIZE(stages); ++s) {
         const VkPipelineShaderStageCreateInfo *stage = stages[s];
         if (!stage)
            continue;
         size_t spirv_size;
         shaders[s].spirv = loonggpu_stage_spirv(device, stage, &spirv_size);
         if (!shaders[s].spirv) {
            result = VK_ERROR_INITIALIZATION_FAILED;
            break;
         }
         if (feedback && feedback->pipelineStageCreationFeedbackCount)
            shaders[s].compile_duration = &compile_ns[s];
         shaders[s].word_count = spirv_size / sizeof(uint32_t);
         shaders[s].entrypoint = stage->pName;
         const VkSpecializationInfo *spec = stage->pSpecializationInfo;
         if (spec && spec->mapEntryCount) {
            shaders[s].specialization = vk_spec_info_to_nir_spirv(spec);
            if (!shaders[s].specialization) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
               break;
            }
         }
      }

      if (!pipeline->rasterizer_discard && ci->pRasterizationState && !pipeline->dynamic_depth_bias) {
         const VkDepthBiasRepresentationInfoEXT *bias = vk_find_struct_const(
            ci->pRasterizationState->pNext, DEPTH_BIAS_REPRESENTATION_INFO_EXT);
         if (bias)
            pipeline->depth_bias_representation = bias->depthBiasRepresentation;
      }
      pipeline->depth_bias_format = rendering ? rendering->depthAttachmentFormat : VK_FORMAT_UNDEFINED;
      const bool dynamic_bias_replay = device->vk.enabled_features.floatRepresentation ||
         (vk_format_has_float_depth(pipeline->depth_bias_format) &&
          device->vk.enabled_features.leastRepresentableValueForceUnormRepresentation) ||
         loonggpu_fixed_bias_shift(pipeline->depth_bias_format,
            VK_DEPTH_BIAS_REPRESENTATION_LEAST_REPRESENTABLE_VALUE_FORMAT_EXT) != 0;
      if (vk_format_has_depth(pipeline->depth_bias_format) &&
          (pipeline->depth_bias_enable || pipeline->dynamic_depth_bias_enable) &&
          (pipeline->dynamic_depth_bias ? dynamic_bias_replay :
           loonggpu_needs_primitive_bias(pipeline->depth_bias_format, pipeline->depth_bias_representation,
                                         pipeline->depth_bias_constant_factor)))
         pipeline->dynamic_program_mask |= LOONGGPU_PRIMITIVE_DEPTH_BIAS;

      bool app_hit = true;
      if (pipeline->rasterizer_discard)
         pipeline->dynamic_program_mask = 0;
      else if (!fragment_stage || !multisample)
         pipeline->dynamic_program_mask &= ~(LOONGGPU_ALPHA_TO_COVERAGE | LOONGGPU_ALPHA_TO_ONE);

      /* Compile the base last so all clones inherit the original color state. */
      for (int state = pipeline->dynamic_program_mask; state >= 0 && result == VK_SUCCESS; state--) {
         if (state & ~pipeline->dynamic_program_mask)
            continue;
         struct loonggpu_pipeline *variant = pipeline;
         if (state) {
            variant = loonggpu_alloc_graphics_variant(device, pAllocator, pipeline);
            if (!variant) {
               result = VK_ERROR_OUT_OF_HOST_MEMORY;
               break;
            }
            pipeline->program_variants[state] = variant;
         }
         if (pipeline->dynamic_program_mask & LOONGGPU_DEPTH_CLIP_DISABLE)
            variant->depth_clip_disable = (state & LOONGGPU_DEPTH_CLIP_DISABLE) != 0;
         if (pipeline->dynamic_program_mask & LOONGGPU_NEGATIVE_ONE_TO_ONE)
            variant->negative_one_to_one = (state & LOONGGPU_NEGATIVE_ONE_TO_ONE) != 0;
         shaders[0].negative_one_to_one = variant->negative_one_to_one;
         shaders[1].primitive_depth_bias = (state & LOONGGPU_PRIMITIVE_DEPTH_BIAS) != 0;
         const VkSampleMask empty_mask = 0;
         VkPipelineMultisampleStateCreateInfo ms;
         if (multisample) {
            ms = *multisample;
            if (pipeline->dynamic_program_mask & LOONGGPU_FOUR_SAMPLES) {
               variant->samples = state & LOONGGPU_FOUR_SAMPLES ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
               ms.rasterizationSamples = variant->samples;
            }
            if (pipeline->dynamic_program_mask & LOONGGPU_PARTIAL_SAMPLE_MASK) {
               const bool partial = state & LOONGGPU_PARTIAL_SAMPLE_MASK;
               variant->reads_sample_mask = partial && variant->samples == VK_SAMPLE_COUNT_4_BIT;
               ms.pSampleMask = partial && !variant->reads_sample_mask ? &empty_mask : NULL;
            }
            if (pipeline->dynamic_program_mask & LOONGGPU_ALPHA_TO_COVERAGE)
               ms.alphaToCoverageEnable = (state & LOONGGPU_ALPHA_TO_COVERAGE) != 0;
            if (pipeline->dynamic_program_mask & LOONGGPU_ALPHA_TO_ONE)
               ms.alphaToOneEnable = (state & LOONGGPU_ALPHA_TO_ONE) != 0;
         }
         const bool force_depth_coverage = force_single_sample_depth_coverage && variant->samples == VK_SAMPLE_COUNT_1_BIT;
         result = loonggpu_link_graphics_variants(device, vk_pipeline_cache_from_handle(pipelineCache),
                                                  pAllocator, flags, variant, shaders, color_formats, color_count,
                                                  multisample ? &ms : NULL, force_depth_coverage, &descriptors,
                                                  vertex_divisors, vertex_zero_stride_mask, &app_hit);
      }

      for (unsigned s = 0; s < ARRAY_SIZE(shaders); ++s)
         vtn_free_specialization(shaders[s].specialization);

      if (result != VK_SUCCESS) {
         if (result != VK_PIPELINE_COMPILE_REQUIRED)
            result = vk_errorf(device, result, "graphics shaders did not compile");
         goto fail;
      }

      if (feedback) {
         *feedback->pPipelineCreationFeedback = loonggpu_creation_feedback(start, app_hit);
         /* Linked cache entries cover all stages. Only publish separate
          * timings for stages whose code was generated during this call. */
         for (unsigned s = 0; s < ARRAY_SIZE(stages); s++) {
            if (compile_ns[s]) {
               unsigned index = stages[s] - ci->pStages;
               feedback->pPipelineStageCreationFeedbacks[index] = (VkPipelineCreationFeedback){
                  .flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT,
                  .duration = compile_ns[s],
               };
            }
         }
      }
      pPipelines[i] = loonggpu_pipeline_to_handle(pipeline);
      continue;

fail:
      if (pipeline)
         loonggpu_DestroyPipeline(_device, loonggpu_pipeline_to_handle(pipeline), pAllocator);
      batch_result = result;
      stopped = flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT;
   }

   return batch_result;
}
