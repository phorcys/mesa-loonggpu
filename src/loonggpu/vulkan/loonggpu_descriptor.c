/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 *
 * Descriptor objects.
 *
 * A set has one 64-byte slot per allocated descriptor. Buffer bindings
 * retain the element state needed for dynamic offsets. Image records and
 * sampler state are packed into the submission's snapshot.
 *
 * Storage images use a raw buffer descriptor followed by image dimensions and
 * row pitch for shader address calculation.
 */
#include <math.h>
#include <string.h>

#include "loonggpu_private.h"

#include "util/macros.h"

#include "loonggpu_entrypoints.h"
#include "loong_descriptor.h"
#include "lg200_cmd_pack.h"
#include "loonggpu_format.h"

#include "vk_alloc.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"

_Static_assert(LOONGGPU_TEXTURE_MASK_OFFSET == LCO_ABI_VK_IMAGE_METADATA_OFFSET,
               "image metadata must follow the hardware descriptor");
_Static_assert(LOONGGPU_DESCRIPTOR_SETS == LCO_ABI_VK_DESCRIPTOR_SET_MASK + 1u,
               "bound descriptor sets must match the shader handle index");
_Static_assert(2 * LOONGGPU_UPDATE_AFTER_BIND_SLOTS * LOONG_DESCRIPTOR_SLOT_SIZE - 1 <= LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK,
               "descriptor table must fit the compiler handle window");

static bool
loonggpu_sampler_record_init(struct loonggpu_sampler_record *record,
                             struct loonggpu_sampler *sampler)
{
   const VkSamplerCreateInfo *info = &sampler->info;
   record->sparse_state = info->addressModeU | info->addressModeV << 3 |
                          info->addressModeW << 6 | info->minFilter << 9 |
                          info->magFilter << 10 | info->mipmapMode << 11 |
                          info->unnormalizedCoordinates << 12;
   record->non_seamless_cube = sampler->info.flags & VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
   record->same_filter = sampler->info.minFilter == sampler->info.magFilter;
   record->max_taps = sampler->info.anisotropyEnable ?
      (uint32_t)ceilf(CLAMP(sampler->info.maxAnisotropy, 1.0f, 16.0f)) : 1;
   return loonggpu_sampler_pack_descriptor(sampler, record->words);
}

static bool
loonggpu_descriptor_type_is_buffer(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      return true;
   default:
      return false;
   }
}

static void
loonggpu_hash_sampler(struct mesa_blake3 *hash, const VkSamplerCreateInfo *info)
{
   /* No pointers or padding: distinct handles with identical definitions
    * have the same identity. */
#define HASH_FIELD(field) _mesa_blake3_update(hash, &info->field, sizeof(info->field))
   HASH_FIELD(flags);
   HASH_FIELD(magFilter); HASH_FIELD(minFilter); HASH_FIELD(mipmapMode);
   HASH_FIELD(addressModeU); HASH_FIELD(addressModeV); HASH_FIELD(addressModeW);
   HASH_FIELD(mipLodBias); HASH_FIELD(anisotropyEnable); HASH_FIELD(maxAnisotropy);
   HASH_FIELD(compareEnable); HASH_FIELD(compareOp);
   HASH_FIELD(minLod); HASH_FIELD(maxLod); HASH_FIELD(borderColor);
   HASH_FIELD(unnormalizedCoordinates);
#undef HASH_FIELD
}

static uint32_t
loonggpu_binding_slots(const VkDescriptorSetLayoutBinding *binding)
{
   return binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ?
          (binding->descriptorCount != 0) : binding->descriptorCount;
}

/* A combined sampler array has one physical stride, including elements
 * whose conversion needs fewer planes than the largest element. */
static unsigned
binding_planes(const VkDescriptorSetLayoutBinding *b)
{
   unsigned planes = 1;
   if (b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER && b->pImmutableSamplers) {
      for (unsigned i = 0; i < b->descriptorCount; i++) {
         VK_FROM_HANDLE(loonggpu_sampler, sampler, b->pImmutableSamplers[i]);
         if (sampler && sampler->conversion.format != VK_FORMAT_UNDEFINED)
            planes = MAX2(planes, vk_format_get_plane_count(sampler->conversion.format));
      }
   }
   return planes;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDescriptorSetLayout(VkDevice _device,
                                   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_descriptor_set_layout *layout;

   VkDescriptorSetLayoutSupport support = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT};
   loonggpu_GetDescriptorSetLayoutSupport(_device, pCreateInfo, &support);
   if (!support.supported)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   /* The layout pays for the slots it declares, not for the hardware table's
    * maximum: bindings and the immutable-sampler rows share its allocation. */
   size_t slot_total = 0;
   bool has_immutable = false;
   size_t conversion_count = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];
      const unsigned planes = binding_planes(binding);
      slot_total += loonggpu_binding_slots(binding) * planes;
      if (planes > 1)
         conversion_count += binding->descriptorCount;
      if (binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
          binding->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
         has_immutable |= binding->pImmutableSamplers != NULL;
   }
   VK_MULTIALLOC(ma);
   vk_multialloc_add(&ma, &layout, struct loonggpu_descriptor_set_layout, 1);
   VK_MULTIALLOC_DECL(&ma, struct loonggpu_descriptor_binding, bindings, pCreateInfo->bindingCount);
   VK_MULTIALLOC_DECL(&ma, BITSET_WORD, mask, BITSET_WORDS(slot_total));
   VK_MULTIALLOC_DECL(&ma, struct loonggpu_sampler_record, samplers, has_immutable ? slot_total : 0);
   VK_MULTIALLOC_DECL(&ma, struct loonggpu_sampler_conversion, conversions, conversion_count);
   if (!vk_descriptor_set_layout_multizalloc(&device->vk, &ma, pCreateInfo))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   layout->bindings = bindings;
   layout->immutable_mask = mask;
   layout->immutable_samplers = samplers;

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags =
      vk_find_struct_const(pCreateInfo->pNext, DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   layout->binding_count = pCreateInfo->bindingCount;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];

      if (flags && flags->bindingCount &&
          (flags->pBindingFlags[i] & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
         layout->variable_count = true;
      layout->bindings[i] = (struct loonggpu_descriptor_binding) {
         .binding = binding->binding,
         .type = binding->descriptorType,
         .count = loonggpu_binding_slots(binding),
         .extra_planes = binding_planes(binding) - 1,
         .inline_size = binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ?
                        binding->descriptorCount : 0,
         .stages = binding->stageFlags,
         .flags = flags && flags->bindingCount ? flags->pBindingFlags[i] : 0,
      };
   }

   /* Canonical binding order is also the Vulkan dynamic-offset order. */
   for (uint32_t i = 1; i < layout->binding_count; i++) {
      struct loonggpu_descriptor_binding binding = layout->bindings[i];
      uint32_t j = i;
      while (j && layout->bindings[j - 1].binding > binding.binding) {
         layout->bindings[j] = layout->bindings[j - 1];
         j--;
      }
      layout->bindings[j] = binding;
   }
   uint32_t next_slot = 0;
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, &layout->vk.flags, sizeof(layout->vk.flags));
   _mesa_blake3_update(&hash, &layout->variable_count, sizeof(layout->variable_count));
   _mesa_blake3_update(&hash, &layout->binding_count, sizeof(layout->binding_count));
   for (uint32_t i = 0; i < layout->binding_count; i++) {
      struct loonggpu_descriptor_binding *b = &layout->bindings[i];
      b->slot = next_slot;
      const unsigned planes = 1 + b->extra_planes;
      next_slot += b->count * planes;
      if (b->extra_planes)
         b->conversions = conversions;
      if (b->inline_size) {
         b->inline_offset = layout->inline_bytes;
         layout->inline_bytes += b->inline_size;
         layout->inline_bindings++;
         _mesa_blake3_update(&hash, &b->inline_size, sizeof(b->inline_size));
      }
      const uint32_t fields[] = {b->binding, b->count ? b->type : 0, b->count, b->count ? b->stages : 0, b->flags};
      _mesa_blake3_update(&hash, fields, sizeof(fields));
      if (b->count && (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          b->type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC))
         layout->vk.dynamic_descriptor_count += b->count;
      const VkDescriptorSetLayoutBinding *source = NULL;
      for (uint32_t j = 0; j < pCreateInfo->bindingCount; j++)
         if (pCreateInfo->pBindings[j].binding == b->binding)
            source = &pCreateInfo->pBindings[j];
      const uint32_t immutable = b->count && source->pImmutableSamplers &&
         (b->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
          b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      _mesa_blake3_update(&hash, &immutable, sizeof(immutable));
      if (!immutable)
         continue;
      b->immutable_isotropic = true;
      for (uint32_t j = 0; j < b->count; j++) {
         VK_FROM_HANDLE(loonggpu_sampler, sampler, source->pImmutableSamplers[j]);
         const unsigned slot = b->slot + j * planes;
         if (!sampler || sampler->unsupported_extension ||
             (sampler->info.flags & ~VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) ||
             !loonggpu_sampler_record_init(&layout->immutable_samplers[slot], sampler)) {
            vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
            return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
         }
         b->immutable_isotropic &= layout->immutable_samplers[slot].max_taps <= 1;
         BITSET_SET(layout->immutable_mask, slot);
         if (b->conversions) {
            conversions[j] = (struct loonggpu_sampler_conversion){
               .state = sampler->conversion,
               .min_filter = sampler->info.minFilter, .mag_filter = sampler->info.magFilter,
               .min_lod = sampler->info.minLod, .max_lod = sampler->info.maxLod,
               .lod_bias = sampler->info.mipLodBias,
            };
            _mesa_blake3_update(&hash, &sampler->conversion, sizeof(sampler->conversion));
            struct loonggpu_sampler chroma = {.info = sampler->info,
                                               .reduction_mode = sampler->reduction_mode};
            chroma.info.minFilter = chroma.info.magFilter = sampler->conversion.chroma_filter;
            unsigned first_plane = 1;
            if (sampler->conversion.format != VK_FORMAT_UNDEFINED) {
               unsigned bits = vk_format_get_bpc(vk_format_get_plane_format(sampler->conversion.format, 0));
               if (bits == 10 || bits == 12) {
                  chroma.info.minFilter = chroma.info.magFilter = VK_FILTER_NEAREST;
                  first_plane = 0;
               }
            }
            for (unsigned p = first_plane; p < planes; p++) {
               loonggpu_sampler_record_init(&layout->immutable_samplers[slot + p], &chroma);
               BITSET_SET(layout->immutable_mask, slot + p);
            }
         }
         loonggpu_hash_sampler(&hash, &sampler->info);
         _mesa_blake3_update(&hash, &sampler->reduction_mode, sizeof(sampler->reduction_mode));
      }
      if (b->conversions)
         conversions += b->count;
   }
   layout->slot_count = next_slot;
   if (device->vk.enabled_features.shaderResourceResidency ||
       device->vk.enabled_features.sparseResidencyImage2D) {
      /* Keep the normal descriptor ABI unchanged. Only the submission
       * snapshot needs room for software residency descriptors. */
      for (unsigned i = 0; i < layout->binding_count; i++) {
         struct loonggpu_descriptor_binding *b = &layout->bindings[i];
         if (!b->count || (b->type != VK_DESCRIPTOR_TYPE_SAMPLER &&
             b->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             b->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && b->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             b->type != VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER &&
             b->type != VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER))
            continue;
         b->sparse_offset = (next_slot + layout->sparse_slots - b->slot) * LOONG_DESCRIPTOR_SLOT_SIZE;
         layout->sparse_slots += b->count * (1 + b->extra_planes);
      }
      _mesa_blake3_update(&hash, &layout->sparse_slots, sizeof(layout->sparse_slots));
   }
   _mesa_blake3_final(&hash, layout->vk.blake3);

   *pSetLayout = loonggpu_descriptor_set_layout_to_handle(layout);

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDescriptorSetLayout(VkDevice _device, VkDescriptorSetLayout _layout,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_descriptor_set_layout, layout, _layout);
   if (layout)
      vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreatePipelineLayout(VkDevice _device,
                              const VkPipelineLayoutCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkPipelineLayout *pPipelineLayout)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   /* Monolithic pipelines consume the full layout. The layout key already
    * includes the independent sets flag in descriptor compatibility. */
   if ((pCreateInfo->flags & ~VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT) ||
       pCreateInfo->setLayoutCount > LOONGGPU_DESCRIPTOR_SETS ||
       pCreateInfo->pushConstantRangeCount >= MESA_VK_MAX_PUSH_CONSTANT_RANGES)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; i++)
      if (!pCreateInfo->pSetLayouts[i])
         return vk_error(device, VK_ERROR_INITIALIZATION_FAILED);
   for (uint32_t i = 0; i < pCreateInfo->pushConstantRangeCount; i++) {
      const VkPushConstantRange *r = &pCreateInfo->pPushConstantRanges[i];
      if (!r->size || (r->offset | r->size) % 4 || r->offset > 128 ||
          r->size > 128 - r->offset)
         return vk_errorf(device, VK_ERROR_INITIALIZATION_FAILED,
                          "invalid push constant range");
   }
   struct loonggpu_pipeline_layout *layout =
      vk_pipeline_layout_zalloc(&device->vk, sizeof(*layout), pCreateInfo);
   if (!layout)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Range array order does not change layout compatibility. */
   for (uint32_t i = 1; i < layout->vk.push_range_count; i++) {
      VkPushConstantRange r = layout->vk.push_ranges[i];
      uint32_t j = i;
      while (j && layout->vk.push_ranges[j - 1].stageFlags > r.stageFlags) {
         layout->vk.push_ranges[j] = layout->vk.push_ranges[j - 1];
         j--;
      }
      layout->vk.push_ranges[j] = r;
   }
   struct mesa_blake3 hash;
   _mesa_blake3_init(&hash);
   _mesa_blake3_update(&hash, &layout->vk.create_flags, sizeof(layout->vk.create_flags));
   _mesa_blake3_update(&hash, &layout->vk.push_range_count, sizeof(layout->vk.push_range_count));
   for (uint32_t i = 0; i < layout->vk.push_range_count; i++) {
      const VkPushConstantRange *r = &layout->vk.push_ranges[i];
      const uint32_t fields[] = {r->stageFlags, r->offset, r->size};
      _mesa_blake3_update(&hash, fields, sizeof(fields));
   }
   layout->key.set_count = layout->vk.set_count;
   for (uint32_t i = 0; i < layout->vk.set_count; i++) {
      _mesa_blake3_update(&hash, layout->vk.set_layouts[i]->blake3, sizeof(blake3_hash));
      _mesa_blake3_final(&hash, layout->key.prefixes[i]);
   }
   *pPipelineLayout = loonggpu_pipeline_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyPipelineLayout(VkDevice _device, VkPipelineLayout _layout,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_pipeline_layout, layout, _layout);
   if (layout)
      vk_pipeline_layout_unref(&device->vk, &layout->vk);
}

/* Pool allocation is externally synchronized. Keep its scratch page across
 * resets and publish it only after the first set can use it. */
static VkResult
loonggpu_descriptor_pool_init_null_page(struct loonggpu_device *device,
                                       struct loonggpu_descriptor_pool *pool)
{
   struct loonggpu_winsys *ws = device->core->ws;
   uint64_t size = loonggpu_winsys_info(ws)->gpu_page_size;
   struct loonggpu_vk_bo *page;
   VkResult result = loonggpu_vk_bo_create(device->core, size,
                                           DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL,
                                           &page);
   if (result != VK_SUCCESS)
      return loonggpu_memory_api_result(result);

   /* A null image samples R32F zero. Allow a distinctive fill for debugging. */
   const char *env = getenv("LOONGGPU_NULL_FILL");
   uint32_t fill = env ? strtoul(env, NULL, 0) : 0;
   if (fill) {
      for (uint64_t i = 0; i < size / sizeof(fill); i++)
         ((uint32_t *)page->map)[i] = fill;
   } else {
      memset(page->map, 0, size);
   }
   pool->null_page = page;
   return VK_SUCCESS;
}

/* Uniform and storage texel buffers share the same buffer-view slots.
 * Account both directions together on allocation and release. */
static VkDescriptorType
pool_bucket(VkDescriptorType type)
{
   return type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ?
          VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : type;
}

static VkResult
loonggpu_create_descriptor_pool(VkDevice _device,
                              const VkDescriptorPoolCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              uint32_t table_stride, VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   struct loonggpu_descriptor_pool *pool;
   *pDescriptorPool = VK_NULL_HANDLE;
   VkResult error = vk_device_check_status(&device->vk);
   if (error != VK_SUCCESS)
      return loonggpu_memory_api_result(error);
   const VkAllocationCallbacks *alloc = pAllocator ? pAllocator : &device->vk.alloc;
   pool = vk_zalloc(alloc, sizeof(*pool), 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!pool)
      return loonggpu_memory_api_result(
         loonggpu_vk_memory_result(device->core, -ENOMEM, VK_ERROR_OUT_OF_HOST_MEMORY));

   vk_object_base_init(&device->vk, &pool->base, VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   pool->alloc = *alloc;
   pool->flags = pCreateInfo->flags;
   pool->max_sets = pCreateInfo->maxSets;
   pool->table_stride = table_stride;
   const VkDescriptorPoolInlineUniformBlockCreateInfo *inline_info =
      vk_find_struct_const(pCreateInfo->pNext, DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO);
   if (inline_info)
      pool->inline_bindings_available = inline_info->maxInlineUniformBlockBindings;
   for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
      const VkDescriptorPoolSize *size = &pCreateInfo->pPoolSizes[i];
      if (size->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         pool->inline_bytes_available += size->descriptorCount;
         continue;
      }
      if (size->type >= ARRAY_SIZE(pool->capacity)) {
         error = VK_ERROR_FEATURE_NOT_PRESENT;
         goto err_pool;
      }
      pool->capacity[pool_bucket(size->type)] += size->descriptorCount;
   }

   if (pool->max_sets && !(pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)) {
      /* Each submission copies the descriptors it consumes into its own GPU
       * buffer. Only the null descriptor's target needs a GPU address here.
       * Allocate the host table without touching unused slots.
       */
      if (pool->max_sets > SIZE_MAX / pool->table_stride) {
         error = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_pool;
      }
      pool->table_map = vk_alloc(&pool->alloc,
                                 (size_t)pool->max_sets * pool->table_stride,
                                 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pool->table_map) {
         error = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_pool;
      }
   }
   if (pool->max_sets) {
      pool->sets = vk_zalloc(&pool->alloc,
                              pool->max_sets * sizeof(*pool->sets), 8,
                              VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pool->sets) {
         error = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto err_pool;
      }
   }

   error = vk_device_check_status(&device->vk);
   if (error != VK_SUCCESS)
      goto err_pool;
   *pDescriptorPool = loonggpu_descriptor_pool_to_handle(pool);

   return VK_SUCCESS;

err_pool:
   vk_free(&pool->alloc, pool->table_map);
   vk_free(&pool->alloc, pool->sets);
   vk_object_base_finish(&pool->base);
   vk_free(&pool->alloc, pool);

   return loonggpu_memory_api_result(
      loonggpu_device_is_lost(device) ? VK_ERROR_DEVICE_LOST : vk_error(device, error));
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_CreateDescriptorPool(VkDevice _device,
                              const VkDescriptorPoolCreateInfo *pCreateInfo,
                              const VkAllocationCallbacks *pAllocator,
                              VkDescriptorPool *pDescriptorPool)
{
   return loonggpu_create_descriptor_pool(_device, pCreateInfo, pAllocator,
                                          LOONGGPU_DESCRIPTOR_TABLE_MAX_BYTES, pDescriptorPool);
}

/* Each push publishes a new snapshot. A pool shares its null page between
 * snapshots and only reserves the supported push table span for each set. */
VkResult
loonggpu_allocate_push_set(struct loonggpu_cmd_buffer *cmd,
                           VkDescriptorSetLayout layout, VkDescriptorSet *set)
{
   VkDevice device = vk_device_to_handle(cmd->vk.base.device);
   struct loonggpu_descriptor_pool *pool = cmd->push_pool;
   if (!pool || pool->set_count == pool->max_sets) {
      const unsigned sets = 16;
      VkDescriptorPoolSize sizes[ARRAY_SIZE(pool->capacity)];
      for (unsigned i = 0; i < ARRAY_SIZE(sizes); i++)
         sizes[i] = (VkDescriptorPoolSize){i, sets * LOONGGPU_MAX_PUSH_DESCRIPTORS};
      const VkDescriptorPoolCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = sets, .poolSizeCount = ARRAY_SIZE(sizes), .pPoolSizes = sizes,
      };
      VkDescriptorPool handle;
      VkResult result = loonggpu_create_descriptor_pool(device, &info, &cmd->vk.pool->alloc,
         LOONGGPU_MAX_PUSH_DESCRIPTORS * LOONG_DESCRIPTOR_SLOT_SIZE, &handle);
      if (result != VK_SUCCESS)
         return result;
      pool = loonggpu_descriptor_pool_from_handle(handle);
      pool->next_push_pool = cmd->push_pool;
      cmd->push_pool = pool;
   }
   const VkDescriptorSetAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = loonggpu_descriptor_pool_to_handle(pool),
      .descriptorSetCount = 1, .pSetLayouts = &layout,
   };
   return loonggpu_AllocateDescriptorSets(device, &info, set);
}

static void
loonggpu_descriptor_set_free(struct loonggpu_device *device,
                             struct loonggpu_descriptor_set *set)
{
   if (!set)
      return;
   struct loonggpu_descriptor_pool *pool = set->pool;
   assert(pool->sets[set->table_slot] == set && pool->set_count);
   pool->sets[set->table_slot] = NULL;
   pool->set_count--;
   for (uint32_t i = 0; i < set->layout->binding_count; i++) {
      const struct loonggpu_descriptor_binding *b = &set->layout->bindings[i];
      if (set->writes[i].count && !b->inline_size) {
         assert(pool->used[pool_bucket(b->type)] >= set->writes[i].count);
         pool->used[pool_bucket(b->type)] -= set->writes[i].count * (1 + b->extra_planes);
      }
   }
   pool->inline_bytes_available += set->inline_bytes;
   pool->inline_bindings_available += set->layout->inline_bindings;
   loonggpu_vk_bo_destroy(device->core, set->inline_data);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   simple_mtx_lock(&device->descriptor_lock);
   for (uint32_t i = 0; i < set->slot_count; i++)
      if (set->image_writes[i].view_link.next)
         list_del(&set->image_writes[i].view_link);
   simple_mtx_unlock(&device->descriptor_lock);
   vk_free(&pool->alloc, set->writes);
   vk_object_base_finish(&set->base);
   vk_free(&pool->alloc, set);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_DestroyDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                               const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_descriptor_pool, pool, _pool);

   if (!pool)
      return;

   for (uint32_t i = 0; i < pool->max_sets; i++)
      loonggpu_descriptor_set_free(device, pool->sets[i]);

   vk_free(&pool->alloc, pool->table_map);

   loonggpu_vk_bo_destroy(device->core, pool->null_page);

   vk_free(&pool->alloc, pool->sets);
   vk_object_base_finish(&pool->base);
   vk_free(&pool->alloc, pool);
}

/* MR-022: a set and a layout are sized by their own layout, not by the
 * hardware table's maximum.  A fixed LOONGGPU_DESCRIPTOR_SLOTS array in either
 * struct is ~40 KiB per set and ~16 KiB per layout, so a reintroduced array
 * should fail to build rather than silently come back. */
_Static_assert(sizeof(struct loonggpu_descriptor_set) <= 512,
               "descriptor set embeds a fixed-size table");
_Static_assert(sizeof(struct loonggpu_descriptor_set_layout) <= 1024,
               "descriptor set layout embeds a fixed-size table");

/* The variable binding is last in canonical binding order. Vulkan counts
 * inline uniform blocks in bytes and all other descriptors in elements. */
static uint32_t
loonggpu_allocated_count(const struct loonggpu_descriptor_set_layout *layout,
                         uint32_t binding,
                         const VkDescriptorSetVariableDescriptorCountAllocateInfo *counts,
                         uint32_t set_index)
{
   if (layout->variable_count && binding == layout->binding_count - 1)
      return counts && counts->descriptorSetCount ? counts->pDescriptorCounts[set_index] : 0;
   const struct loonggpu_descriptor_binding *b = &layout->bindings[binding];
   return b->inline_size ? b->inline_size : b->count;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_AllocateDescriptorSets(VkDevice _device,
                                const VkDescriptorSetAllocateInfo *pAllocateInfo,
                                VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++)
      pDescriptorSets[i] = VK_NULL_HANDLE;
   VkResult result = VK_ERROR_OUT_OF_HOST_MEMORY;
   uint64_t required[ARRAY_SIZE(pool->capacity)] = {0};
   uint64_t inline_bytes = 0, inline_bindings = 0;
   const VkDescriptorSetVariableDescriptorCountAllocateInfo *counts =
      vk_find_struct_const(pAllocateInfo->pNext, DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);
   if (counts && counts->descriptorSetCount &&
       counts->descriptorSetCount != pAllocateInfo->descriptorSetCount)
      return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);

   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(loonggpu_descriptor_set_layout, layout, pAllocateInfo->pSetLayouts[i]);
      if ((layout->vk.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) &&
          !(layout->vk.flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR) &&
          !(pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT))
         return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);
      inline_bindings += layout->inline_bindings;
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct loonggpu_descriptor_binding *binding = &layout->bindings[b];
         uint32_t count = loonggpu_allocated_count(layout, b, counts, i);
         if (binding->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            if (count > binding->inline_size)
               return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);
            inline_bytes += count;
         } else if (count) {
            if (count > binding->count)
               return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);
            required[pool_bucket(binding->type)] += count * (1 + binding->extra_planes);
         }
      }
   }
   for (uint32_t type = 0; type < ARRAY_SIZE(required); type++)
      if (required[type] > pool->capacity[type] - pool->used[type])
         return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);

   if (inline_bytes > pool->inline_bytes_available ||
       inline_bindings > pool->inline_bindings_available ||
       pAllocateInfo->descriptorSetCount > pool->max_sets - pool->set_count ||
       pAllocateInfo->descriptorSetCount > UINT64_MAX - pool->next_serial)
      return vk_error(device, VK_ERROR_OUT_OF_POOL_MEMORY);

   if (pAllocateInfo->descriptorSetCount && !pool->null_page) {
      VkResult result = loonggpu_descriptor_pool_init_null_page(device, pool);
      if (result != VK_SUCCESS)
         return vk_error(device, result);
   }

   uint32_t next_slot = 0;
   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      struct loonggpu_descriptor_set *set;
      struct loonggpu_descriptor_set_layout *layout =
         loonggpu_descriptor_set_layout_from_handle(pAllocateInfo->pSetLayouts[i]);

      set = vk_zalloc(&pool->alloc, sizeof(*set), 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!set)
         goto fail;

      vk_object_base_init(&device->vk, &set->base, VK_OBJECT_TYPE_DESCRIPTOR_SET);
      set->pool = pool;
      set->layout = layout;
      set->slot_count = layout->slot_count;
      set->inline_bytes = layout->inline_bytes;
      if (layout->variable_count) {
         const uint32_t last = layout->binding_count - 1;
         const struct loonggpu_descriptor_binding *b = &layout->bindings[last];
         uint32_t count = loonggpu_allocated_count(layout, last, counts, i);
         if (b->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
            set->inline_bytes = layout->inline_bytes - b->inline_size + count;
            count = count != 0;
         }
         set->slot_count = b->slot + count * (1 + b->extra_planes);
      }

      if (layout->binding_count) {
         /* One linear allocation for bindings and their elements. Do not
          * allocate a maximum-sized element array for every binding. */
         const size_t tail_max = (size_t)set->slot_count *
            (sizeof(struct loong_buffer_descriptor) + sizeof(struct loonggpu_descriptor_buffer) +
             sizeof(struct loonggpu_descriptor_image_write) +
             2 * sizeof(uint64_t) + LOONG_DESCRIPTOR_SLOT_SIZE) + 64;
         if (layout->binding_count > (SIZE_MAX - tail_max) / sizeof(*set->writes)) {
            vk_object_base_finish(&set->base);
            vk_free(&pool->alloc, set);
            goto fail;
         }
         VK_MULTIALLOC(ma);
         vk_multialloc_add(&ma, &set->writes, struct loonggpu_descriptor_write,
                          layout->binding_count);
         vk_multialloc_add(&ma, &set->image_writes,
                           struct loonggpu_descriptor_image_write,
                           set->slot_count);
         VK_MULTIALLOC_DECL(&ma, struct loong_buffer_descriptor, elements, set->slot_count);
         VK_MULTIALLOC_DECL(&ma, struct loonggpu_descriptor_buffer, buffers, set->slot_count);
         VK_MULTIALLOC_DECL(&ma, uint64_t, offsets, set->slot_count);
         VK_MULTIALLOC_DECL(&ma, uint64_t, ranges, set->slot_count);
         if (pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT)
            vk_multialloc_add(&ma, &set->table, uint8_t, set->slot_count * LOONG_DESCRIPTOR_SLOT_SIZE);
         if (!vk_multialloc_zalloc(&ma, &pool->alloc, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
            vk_object_base_finish(&set->base);
            vk_free(&pool->alloc, set);
            goto fail;
         }
         set->write_count = layout->binding_count;
         for (uint32_t b = 0; b < layout->binding_count; b++) {
            set->writes[b].binding = layout->bindings[b].binding;
            set->writes[b].slot = layout->bindings[b].slot;
            set->writes[b].type = layout->bindings[b].type;
            set->writes[b].partially_bound =
               layout->bindings[b].flags & VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            set->writes[b].update_unused = layout->bindings[b].flags &
               (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT);
            set->writes[b].dynamic = layout->bindings[b].count &&
               (layout->bindings[b].type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                layout->bindings[b].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
            /* The layout is the authority on how many offsets this binding
             * consumes, even before an application writes it. */
            set->writes[b].count = MIN2(layout->bindings[b].count,
                                        (set->slot_count - layout->bindings[b].slot) / (1 + layout->bindings[b].extra_planes));
            if (set->writes[b].count) {
               const uint32_t slot = set->writes[b].slot;
               set->writes[b].elements = elements + slot;
               set->writes[b].element_buffers = buffers + slot;
               set->writes[b].element_offsets = offsets + slot;
               set->writes[b].element_ranges = ranges + slot;
            }
         }
      }

      vk_descriptor_set_layout_ref(&layout->vk);
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         if (layout->bindings[b].type != VK_DESCRIPTOR_TYPE_SAMPLER)
            continue;
         for (uint32_t j = 0; j < set->writes[b].count; j++) {
            uint32_t slot = layout->bindings[b].slot + j;
            if (!BITSET_TEST(layout->immutable_mask, slot))
               continue;
            set->image_writes[slot].used = true;
            set->image_writes[slot].type = VK_DESCRIPTOR_TYPE_SAMPLER;
            set->image_writes[slot].sampler_state = LOONGGPU_SAMPLER_PACKED;
            set->image_writes[slot].sampler = layout->immutable_samplers[slot];
         }
      }
      set->serial = ++pool->next_serial;
      while (pool->sets[next_slot])
         next_slot++;
      set->table_slot = next_slot++;
      if (pool->table_map) {
         set->table = (uint8_t *)pool->table_map + (size_t)set->table_slot * pool->table_stride;
         memset(set->table, 0, set->slot_count * LOONG_DESCRIPTOR_SLOT_SIZE);
      }

      simple_mtx_lock(&device->descriptor_lock);
      loonggpu_descriptor_set_pack_images(set);
      simple_mtx_unlock(&device->descriptor_lock);
      pool->sets[set->table_slot] = set;
      pool->set_count++;
      pool->inline_bytes_available -= set->inline_bytes;
      pool->inline_bindings_available -= layout->inline_bindings;
      for (uint32_t b = 0; b < layout->binding_count; b++)
         if (set->writes[b].count && !layout->bindings[b].inline_size)
            pool->used[pool_bucket(layout->bindings[b].type)] += set->writes[b].count * (1 + layout->bindings[b].extra_planes);
      pDescriptorSets[i] = loonggpu_descriptor_set_to_handle(set);
      if (set->inline_bytes) {
         /* The submission snapshots a UBO descriptor for each binding and
          * retains this set's backing mapping until the GPU completes. */
         VkResult alloc_result = loonggpu_vk_bo_create(device->core, set->inline_bytes,
            DRM_LOONGGPU_GEM_CREATE_DEVICE_LOCAL, &set->inline_data);
         if (alloc_result != VK_SUCCESS) {
            result = loonggpu_memory_api_result(alloc_result);
            goto fail;
         }
         uint8_t *table = set->table;
         for (uint32_t b = 0; b < layout->binding_count; b++) {
            const struct loonggpu_descriptor_binding *binding = &layout->bindings[b];
            uint32_t *slot = (uint32_t *)(table + binding->slot * LOONG_DESCRIPTOR_SLOT_SIZE);
            uint32_t bytes = MIN2(binding->inline_size, set->inline_bytes - binding->inline_offset);
            if (bytes && !loong_pack_null_buffer_descriptor(slot,
                   set->inline_data->gpu_va + binding->inline_offset, bytes)) {
               result = VK_ERROR_UNKNOWN;
               goto fail;
            }
         }
      }
   }

   return VK_SUCCESS;

fail:
   for (uint32_t i = 0; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(loonggpu_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         loonggpu_descriptor_set_free(device, set);
      pDescriptorSets[i] = VK_NULL_HANDLE;
   }
   return vk_error(device, result);
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_FreeDescriptorSets(VkDevice _device, VkDescriptorPool _pool,
                            uint32_t descriptorSetCount,
                            const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_descriptor_pool, pool, _pool);

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(loonggpu_descriptor_set, set, pDescriptorSets[i]);

      if (!set)
         continue;
      uint32_t slot = set->table_slot;
      if (slot < pool->max_sets && pool->sets[slot] == set) {
         loonggpu_descriptor_set_free(device, set);
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loonggpu_ResetDescriptorPool(VkDevice _device, VkDescriptorPool _pool,
                             VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(loonggpu_device, device, _device);
   VK_FROM_HANDLE(loonggpu_descriptor_pool, pool, _pool);

   /*
    * Resetting frees every set in the pool, so every binding that referenced
    * one is stale from here on - exactly as if the sets had been freed one by
    * one. Command buffers check this generation, the live slot and serial.
    */
   pool->generation++;

   for (uint32_t i = 0; i < pool->max_sets; i++) {
      loonggpu_descriptor_set_free(device, pool->sets[i]);
      pool->sets[i] = NULL;
   }
   pool->set_count = 0;

   return VK_SUCCESS;
}

struct loonggpu_descriptor_location {
   uint32_t binding_index, element, slot;
};

static void
loonggpu_descriptor_next(const struct loonggpu_descriptor_set *set,
                         struct loonggpu_descriptor_location *loc)
{
   loc->slot += 1 + set->layout->bindings[loc->binding_index].extra_planes;
   loc->element++;
   while (loc->binding_index < set->layout->binding_count &&
          loc->element == set->writes[loc->binding_index].count) {
      loc->binding_index++;
      loc->element = 0;
   }
}

/* Validate the complete span before mutation, then replay a small cursor.
 * Consecutive bindings may spill across zero-count entries but must retain
 * type/stage/immutable form. No allocation can fail in this void API. */
static bool
loonggpu_descriptor_locations(const struct loonggpu_descriptor_set *set,
                              uint32_t binding, uint32_t element, uint32_t count,
                              struct loonggpu_descriptor_location *start)
{
   if (!count)
      return false;
   uint32_t b = 0;
   while (b < set->layout->binding_count && set->layout->bindings[b].binding != binding)
      b++;
   if (b == set->layout->binding_count)
      return false;
   const struct loonggpu_descriptor_binding *first = &set->layout->bindings[b];
   if (first->inline_size) {
      uint32_t bytes = MIN2(first->inline_size, set->inline_bytes - first->inline_offset);
      if (element >= bytes || (element | count) % 4)
         return false;
      *start = (struct loonggpu_descriptor_location){b, element, first->slot};
      uint32_t available = bytes - element;
      while (count > available) {
         if (++b >= set->layout->binding_count)
            return false;
         const struct loonggpu_descriptor_binding *next = &set->layout->bindings[b];
         if (!next->count)
            continue;
         if (!next->inline_size || next->stages != first->stages || next->flags != first->flags)
            return false;
         available += MIN2(next->inline_size, set->inline_bytes - next->inline_offset);
      }
      return true;
   }
   if (count > set->slot_count || element >= set->writes[b].count)
      return false;
   *start = (struct loonggpu_descriptor_location){b, element, first->slot + element * (1 + first->extra_planes)};
   struct loonggpu_descriptor_location loc = *start;
   bool immutable = BITSET_TEST(set->layout->immutable_mask, first->slot);
   for (uint32_t i = 0; i < count; i++) {
      if (loc.binding_index == set->layout->binding_count)
         return false;
      const struct loonggpu_descriptor_binding *next = &set->layout->bindings[loc.binding_index];
      if (next->type != first->type || next->stages != first->stages || next->flags != first->flags ||
          !!BITSET_TEST(set->layout->immutable_mask, next->slot) != immutable)
         return false;
      loonggpu_descriptor_next(set, &loc);
   }
   return true;
}

static uint8_t *
loonggpu_descriptor_slot(struct loonggpu_descriptor_set *set, uint32_t slot)
{
   assert(slot < set->slot_count);
   return set->table + slot * LOONG_DESCRIPTOR_SLOT_SIZE;
}

static void
loonggpu_descriptor_immutable(struct loonggpu_descriptor_set *set, uint32_t slot,
                              struct loonggpu_descriptor_image_write *record)
{
   if (BITSET_TEST(set->layout->immutable_mask, slot)) {
      record->sampler_state = LOONGGPU_SAMPLER_PACKED;
      record->sampler = set->layout->immutable_samplers[slot];
   }
}

/* Template entries and ordinary writes share the layout walk. The template
 * supplies its own byte stride, including zero for a repeated descriptor. */
static void
loonggpu_write_descriptors(struct loonggpu_descriptor_set *set,
                           uint32_t binding, uint32_t element, uint32_t count,
                           VkDescriptorType type, const void *data, size_t stride)
{
   struct loonggpu_descriptor_location location;
   if (!data || !loonggpu_descriptor_locations(set, binding, element, count, &location) ||
       set->layout->bindings[location.binding_index].type != type)
      return;
   simple_mtx_t *lock = loonggpu_set_descriptor_lock(set);
   simple_mtx_lock(lock);
   if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      const uint32_t offset = set->layout->bindings[location.binding_index].inline_offset;
      memcpy((uint8_t *)set->inline_data->map + offset + element, data, count);
      simple_mtx_unlock(lock);
      return;
   }
   const bool storage_texel = type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
   const bool uniform_texel = type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
   const bool texel_type = storage_texel || uniform_texel;
   const bool buffer_type = loonggpu_descriptor_type_is_buffer(type);
   for (uint32_t d = 0; d < count; d++) {
      if (d)
         loonggpu_descriptor_next(set, &location);
      const struct loonggpu_descriptor_location *loc = &location;
      const uint8_t *payload = (const uint8_t *)data + (size_t)d * stride;
      if (!buffer_type && !texel_type) {
         VkDescriptorImageInfo image;
         memcpy(&image, payload, sizeof(image));
         struct loonggpu_image_view *view = type == VK_DESCRIPTOR_TYPE_SAMPLER ? NULL :
            loonggpu_image_view_from_handle(image.imageView);
         for (unsigned p = 0; p <= set->layout->bindings[loc->binding_index].extra_planes; p++) {
            const unsigned slot = loc->slot + p;
            struct loonggpu_image_view *plane_view = view && view->plane_views[0] ?
               loonggpu_image_view_from_handle(view->plane_views[p]) : p == 0 ? view : NULL;
            struct loonggpu_descriptor_image_write *record = &set->image_writes[slot];
            if (record->view_link.next)
               list_del(&record->view_link);
            *record = (struct loonggpu_descriptor_image_write){
               .used = p == 0 || plane_view, .type = type,
               .partially_bound = set->writes[loc->binding_index].partially_bound,
               .update_unused = set->writes[loc->binding_index].update_unused,
               .view = plane_view,
            };
            if (record->view)
               list_add(&record->view_link, &record->view->descriptors);
            if (BITSET_TEST(set->layout->immutable_mask, slot))
               loonggpu_descriptor_immutable(set, slot, record);
            else if ((type == VK_DESCRIPTOR_TYPE_SAMPLER ||
                      type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) && image.sampler) {
               struct loonggpu_sampler *sampler = loonggpu_sampler_from_handle(image.sampler);
               record->sampler_state = loonggpu_sampler_record_init(&record->sampler, sampler) ?
                  LOONGGPU_SAMPLER_PACKED : LOONGGPU_SAMPLER_INVALID;
            }
         }
         continue;
      }
      struct loonggpu_descriptor_write *state = &set->writes[loc->binding_index];
      VkDescriptorBufferInfo info = {0};
      struct loong_buffer_descriptor value = {0};
      unsigned storage_stride = 0, format_index = 0;
      if (texel_type) {
         VkBufferView handle;
         memcpy(&handle, payload, sizeof(handle));
         VK_FROM_HANDLE(loonggpu_buffer_view, view, handle);
         if (view && storage_texel) {
            storage_stride = loonggpu_storage_format_size(view->format);
            format_index = loonggpu_storage_format_index(vk_format_to_pipe_format(view->format));
         }
         if (view && view->buffer->memory &&
             (storage_stride || (uniform_texel && loonggpu_texel_buffer_format(view->format, &value)))) {
            info = (VkDescriptorBufferInfo){
               .buffer = loonggpu_buffer_to_handle(view->buffer),
               .offset = view->offset,
               .range = view->range,
            };
            value.address = view->buffer->gpu_va + view->offset;
            value.size = view->range;
         }
      } else {
         memcpy(&info, payload, sizeof(info));
      }
      VK_FROM_HANDLE(loonggpu_buffer, buffer, info.buffer);
      uint64_t available = buffer && info.offset <= buffer->size ? buffer->size - info.offset : 0;
      uint64_t range = info.range == VK_WHOLE_SIZE ? available : MIN2(info.range, available);
      if (!uniform_texel && buffer && range && range <= UINT32_MAX) {
         value = (struct loong_buffer_descriptor){
            .address = buffer->gpu_va + info.offset, .size = range,
            .swizzle = {LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_Y,
                        LOONG_DESCRIPTOR_CHANNEL_Z, LOONG_DESCRIPTOR_CHANNEL_W},
            .number_format = LOONG_BUFFER_NUMBER_FORMAT_FLOAT,
            .data_format = LOONG_BUFFER_DATA_FORMAT_R32,
         };
         /* Sub-dword accesses can read or update the containing word.
          * Keep that word accessible even at either end of the view. */
         if (storage_stride && storage_stride < 4) {
            unsigned prefix = value.address & 3;
            value.address -= prefix;
            value.size = ALIGN_POT(range + prefix, 4);
         }
      }
      uint32_t *slot = (uint32_t *)loonggpu_descriptor_slot(set, loc->slot);
      memset(slot, 0, LOONG_DESCRIPTOR_SLOT_SIZE);
      if (value.size && loong_pack_buffer_descriptor(slot, &value)) {
         if (uniform_texel)
            slot[LOONG_BUFFER_DESCRIPTOR_DWORDS] = value.size / value.stride;
         if (storage_stride) {
            STATIC_ASSERT(LOONGGPU_MAX_TEXEL_BUFFER_ELEMENTS < (1u << LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT));
            unsigned prefix = (buffer->gpu_va + info.offset) - value.address;
            slot[LOONGGPU_STORAGE_IMAGE_EXTENT_OFFSET / sizeof(*slot) + 2] =
               (range / storage_stride) | (prefix << LOONGGPU_TEXEL_BUFFER_OFFSET_SHIFT) |
               (format_index << LOONGGPU_STORAGE_IMAGE_FORMAT_SHIFT);
         }
      } else {
         value.size = 0;
      }
      state->elements[loc->element] = value;
      state->element_buffers[loc->element] = (struct loonggpu_descriptor_buffer){0};
      if (value.size)
         state->element_buffers[loc->element] = (struct loonggpu_descriptor_buffer){
            .va = buffer->va, .token = buffer->va_token, .size = buffer->size,
         };
      if (value.size && texel_type && buffer->sparse && buffer->memory->residency) {
         struct loonggpu_vk_bo *map = buffer->memory->residency;
         struct loonggpu_descriptor_buffer *element = &state->element_buffers[loc->element];
         element->residency_va = map->va;
         element->residency_token = loonggpu_winsys_va_token(map->bo->ws, map->va);
         element->residency_gpu_va = map->gpu_va;
         element->residency_bytes = map->size;
         element->texel_bytes = uniform_texel ? value.stride : storage_stride;
      }
      state->element_offsets[loc->element] = value.size ? info.offset : 0;
      state->element_ranges[loc->element] = value.size ? range : 0;
   }
   loonggpu_descriptor_set_pack_images(set);
   simple_mtx_unlock(lock);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_UpdateDescriptorSets(VkDevice _device, uint32_t descriptorWriteCount,
                              const VkWriteDescriptorSet *pDescriptorWrites,
                              uint32_t descriptorCopyCount,
                              const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *write = &pDescriptorWrites[i];
      VK_FROM_HANDLE(loonggpu_descriptor_set, set, write->dstSet);
      const void *data;
      size_t stride;
      if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         const VkWriteDescriptorSetInlineUniformBlock *block =
            vk_find_struct_const(write->pNext, WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
         if (!block || block->dataSize != write->descriptorCount)
            continue;
         data = block->pData;
         stride = 1;
      } else if (loonggpu_descriptor_type_is_buffer(write->descriptorType)) {
         data = write->pBufferInfo;
         stride = sizeof(*write->pBufferInfo);
      } else if (write->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                 write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
         data = write->pTexelBufferView;
         stride = sizeof(*write->pTexelBufferView);
      } else {
         data = write->pImageInfo;
         stride = sizeof(*write->pImageInfo);
      }
      loonggpu_write_descriptors(set, write->dstBinding, write->dstArrayElement,
                                 write->descriptorCount, write->descriptorType, data, stride);
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[i];
      VK_FROM_HANDLE(loonggpu_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(loonggpu_descriptor_set, dst, copy->dstSet);
      struct loonggpu_descriptor_location from, to;
      if (!copy->descriptorCount)
         continue;
      if (!loonggpu_descriptor_locations(src, copy->srcBinding, copy->srcArrayElement, copy->descriptorCount, &from) ||
          !loonggpu_descriptor_locations(dst, copy->dstBinding, copy->dstArrayElement, copy->descriptorCount, &to) ||
          src->layout->bindings[from.binding_index].type != dst->layout->bindings[to.binding_index].type)
         continue;
      simple_mtx_t *lock = loonggpu_set_descriptor_lock(dst);
      if (src->layout->bindings[from.binding_index].inline_size) {
         const uint32_t src_offset = src->layout->bindings[from.binding_index].inline_offset;
         const uint32_t dst_offset = dst->layout->bindings[to.binding_index].inline_offset;
         simple_mtx_lock(lock);
         memcpy((uint8_t *)dst->inline_data->map + dst_offset + to.element,
                (uint8_t *)src->inline_data->map + src_offset + from.element,
                copy->descriptorCount);
         simple_mtx_unlock(lock);
         continue;
      }
      /* Vulkan forbids overlapping source/destination ranges in one set
       * (VUID-VkCopyDescriptorSet-srcSet-00349). Copy each element directly;
       * a table-sized temporary would add a large, unnecessary stack frame. */
      if (src == dst && from.slot < to.slot + copy->descriptorCount &&
          to.slot < from.slot + copy->descriptorCount)
         continue;
      simple_mtx_lock(lock);
      for (uint32_t d = 0; d < copy->descriptorCount; d++) {
         const struct loonggpu_descriptor_write *source = &src->writes[from.binding_index];
         struct loonggpu_descriptor_write *target = &dst->writes[to.binding_index];
         target->elements[to.element] = source->elements[from.element];
         target->element_buffers[to.element] = source->element_buffers[from.element];
         target->element_offsets[to.element] = source->element_offsets[from.element];
         target->element_ranges[to.element] = source->element_ranges[from.element];
         for (unsigned p = 0; p <= dst->layout->bindings[to.binding_index].extra_planes; p++) {
            struct loonggpu_descriptor_image_write *record = &dst->image_writes[to.slot + p];
            if (record->view_link.next)
               list_del(&record->view_link);
            if (p > src->layout->bindings[from.binding_index].extra_planes) {
               *record = (struct loonggpu_descriptor_image_write){0};
               continue;
            }
            *record = src->image_writes[from.slot + p];
            record->partially_bound = target->partially_bound;
            record->update_unused = target->update_unused;
            if (record->view)
               list_add(&record->view_link, &record->view->descriptors);
            loonggpu_descriptor_immutable(dst, to.slot + p, record);
            memcpy(loonggpu_descriptor_slot(dst, to.slot + p), loonggpu_descriptor_slot(src, from.slot + p),
                   LOONG_DESCRIPTOR_SLOT_SIZE);
         }
         loonggpu_descriptor_next(src, &from);
         loonggpu_descriptor_next(dst, &to);
      }
      loonggpu_descriptor_set_pack_images(dst);
      simple_mtx_unlock(lock);
   }
}


VKAPI_ATTR void VKAPI_CALL
loonggpu_UpdateDescriptorSetWithTemplate(VkDevice _device,
                                         VkDescriptorSet _descriptorSet,
                                         VkDescriptorUpdateTemplate _template,
                                         const void *pData)
{
   VK_FROM_HANDLE(loonggpu_descriptor_set, set, _descriptorSet);
   VK_FROM_HANDLE(vk_descriptor_update_template, templ, _template);

   if (!templ || !pData)
      return;

   for (uint32_t e = 0; e < templ->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry = &templ->entries[e];
      loonggpu_write_descriptors(set, entry->binding, entry->array_element,
                                 entry->array_count, entry->type,
                                 (const uint8_t *)pData + entry->offset, entry->stride);
   }
}
/*
 * Pack image/sampler metadata into the supplied table. Updates target the
 * pool table; execution targets a private table, so draws never rewrite shared
 * descriptor bytes while another queue may be reading them.
 */
static bool
loonggpu_pack_storage_image(const struct loonggpu_image_view *view, uint8_t *slot)
{
   if (!view || !view->image || !(view->image->memory || view->image->owned_bo) ||
       !(view->vk.usage & VK_IMAGE_USAGE_STORAGE_BIT) ||
       (view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_3D &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_CUBE_ARRAY &&
        view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY))
      return false;

   const struct loonggpu_image *image = view->image;
   const unsigned mip = view->vk.base_mip_level;
   const struct loonggpu_image_level *level = view->block_texel ?
      &image->compressed_levels[mip] : &image->levels[mip];
   const bool has_level = view->block_texel || image->layer_stride;
   const uint64_t pitch = has_level ? level->row_pitch : image->row_pitch;
   const uint64_t size = has_level ? level->size : image->level_bytes;
   const bool volume = view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D;
   /* Sliced 3D views rebase storage access within the selected mip. Texture
    * descriptors still represent the full mip. */
   const unsigned first_slice = volume ?
      view->vk.storage.z_slice_offset : view->vk.base_array_layer;
   const unsigned layers = volume ?
      view->vk.storage.z_slice_count : view->vk.layer_count;
   const uint64_t stride = view->block_texel ? (volume ? size : 0) :
      loonggpu_image_slice_offset(image, mip, 1);
   const uint64_t offset = view->block_texel ?
      loonggpu_image_raw_slice_offset(image, mip, first_slice) :
      level->offset + stride * first_slice;
   const uint64_t range = size + stride * (layers - 1);
   if (!image->gpu_va || image->tile2 ||
       range > UINT32_MAX || offset + range > UINT32_MAX ||
       pitch > BITFIELD_MASK(LOONGGPU_STORAGE_IMAGE_PITCH_BITS))
      return false;

   const uint64_t address = image->gpu_va + offset;
   const unsigned block_size = loonggpu_storage_format_size(view->vk.format);
   if (!block_size)
      return false;
   const uint64_t descriptor_size = block_size == 1 ? ALIGN_POT(range, 4) : range;
   if (descriptor_size > UINT32_MAX ||
       (block_size == 1 && address % 4) ||
       !loong_pack_null_buffer_descriptor((uint32_t *)slot, address, descriptor_size))
      return false;

   /* get_ssbo_size reads dword 2 of each auxiliary descriptor. */
   uint32_t extent = (loonggpu_storage_format_index(vk_format_to_pipe_format(view->vk.format))
                      << LOONGGPU_STORAGE_IMAGE_FORMAT_SHIFT) | view->vk.extent.width |
                     (view->vk.extent.height << LOONGGPU_STORAGE_IMAGE_DIM_BITS);
   if (loonggpu_color_view_tiled(view))
      extent |= LOONGGPU_STORAGE_IMAGE_TILED_BIT;
   ((uint32_t *)(slot + LOONGGPU_STORAGE_IMAGE_EXTENT_OFFSET))[2] = extent;
   ((uint32_t *)(slot + LOONGGPU_STORAGE_IMAGE_SLICE_OFFSET))[2] = layers > 1 ? stride : 0;
   ((uint32_t *)(slot + LOONGGPU_STORAGE_IMAGE_PITCH_OFFSET))[2] =
      (uint32_t)pitch | (layers << LOONGGPU_STORAGE_IMAGE_PITCH_BITS);
   return true;
}

/* An independent sampler can select an image in a different descriptor set.
 * Keep these flags across the complete dispatch snapshot. */
struct loonggpu_fixed_border_state {
   uint16_t unsampled;
   bool opaque;
   bool separate_opaque;
   bool incompatible_image;
};

static bool
loonggpu_fixed_opaque_format(const uint32_t *image)
{
   struct LG200_IMAGE_DESCRIPTOR desc;
   if (!LG200_IMAGE_DESCRIPTOR_unpack(image, &desc))
      return false;
   /* Opaque channels in integer and signed-normalized images use the full
    * bit pattern of the component. Vulkan requires numeric one. */
   return desc.data_format != LG200_IMAGE_DATA_FORMAT_RGTC1 &&
          desc.data_format != LG200_IMAGE_DATA_FORMAT_RGTC2 &&
          desc.data_format != LG200_IMAGE_DATA_FORMAT_DEPTH &&
          (desc.number_format == LG200_IMAGE_NUMBER_FORMAT_UNORM ||
           desc.number_format == LG200_IMAGE_NUMBER_FORMAT_SRGB ||
           desc.number_format == LG200_IMAGE_NUMBER_FORMAT_FLOAT);
}

static bool
loonggpu_descriptor_pack_images(const struct loonggpu_descriptor_set *set,
                                uint8_t *table, bool *uses_border_table,
                                struct loonggpu_fixed_border_state *fixed,
                                uint32_t view_index)
{
   uint32_t null_desc[8] = { 0 };
   bool have_null;

   if (!set || !set->pool)
      return false;

   /*
    * The image a null descriptor names: one texel that lives in the pool's
    * scratch page, R32F so any channel read is defined, zero extent so the
    * size and level queries report nothing (robustness2 nullDescriptor).  A
    * cleared slot is not a null descriptor: its address is zero, and a shader
    * that samples it asks the engine to fetch unmapped memory.
    */
   const struct loong_image_descriptor null_values = {
      .address = set->pool->null_page ? set->pool->null_page->gpu_va : 0,
      .data_format = LG200_IMAGE_DATA_FORMAT_R32,
      .number_format = LG200_IMAGE_NUMBER_FORMAT_FLOAT,
      .width = 0,
      .height = 0,
      .depth = 1,
      .swizzle = {
         LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_X,
         LOONG_DESCRIPTOR_CHANNEL_X, LOONG_DESCRIPTOR_CHANNEL_X,
      },
      .pitch = 1,
      .type = LG200_IMAGE_TYPE_1D,
   };

   have_null = null_values.address != 0 &&
      loong_pack_image_descriptor(null_desc, &null_values);

   bool valid = true;

   for (uint32_t slot_index = 0; slot_index < set->slot_count; slot_index++) {
      const struct loonggpu_descriptor_image_write *record =
         &set->image_writes[slot_index];
      uint8_t *slot;

      /*
       * Only the slots this pass owns may be rewritten.  A slot holds one
       * descriptor of whatever type its binding declares; clearing every slot
       * first wiped the buffer descriptors vkUpdateDescriptorSets had written -
       * a UBO binding read back as zero on the device although the table was
       * correct right up to the draw, and SSBOs and texel buffers failed the
       * same way.  Slots this pass does not own keep what the update wrote.
       */
      if (!record->used)
         continue;

      slot = table +
         (uint64_t)slot_index * LOONG_DESCRIPTOR_SLOT_SIZE;

      /* Clear first: a slot whose image lost its memory must not keep
       * pointing at the previous allocation. */
      memset(slot, 0, LOONG_DESCRIPTOR_SLOT_SIZE);
      if ((record->partially_bound || record->update_unused) && record->type != VK_DESCRIPTOR_TYPE_SAMPLER &&
          (!record->view || !record->view->image ||
           !(record->view->image->memory || record->view->image->owned_bo)))
         continue;
      if (record->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
         valid &= loonggpu_pack_storage_image(record->view, slot);
         continue;
      }
      if (have_null)
         memcpy(slot, null_desc, sizeof(null_desc));

      if (record->type != VK_DESCRIPTOR_TYPE_SAMPLER) {
         struct loonggpu_image_view *view = record->view;
         struct loonggpu_image_view input;
         if (view && record->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT) {
            input = *view;
            input.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
            /* Bound sets can include input attachments unused by this subpass. */
            if (view_index < input.vk.layer_count)
               input.vk.base_array_layer += view_index;
            input.vk.layer_count = 1;
            view = &input;
         }
         if (!view || !view->image ||
             !(view->image->memory || view->image->owned_bo) ||
             !loonggpu_image_pack_descriptor(view, (uint32_t *)slot)) {
            if (!view && have_null &&
                set->pool->base.device->enabled_features.nullDescriptor)
               goto sampler;
            if (uses_border_table && getenv("LOONGGPU_DEBUG"))
               fprintf(stderr, "loonggpu: image descriptor slot=%u type=%u view=%u format=%u\n",
                       slot_index, record->type, !!view, view ? view->vk.format : 0);
            /* Leave the slot cleared (the shader would read a zero base
             * address) and remember that this set cannot be drawn with. */
            valid = false;
            continue;
         }
         uint32_t *mask = (uint32_t *)(slot + LOONGGPU_TEXTURE_MASK_OFFSET);
         mask[0] = view->vk.level_count;
         /* The hardware uses the allocation's last mip for array layer stride.
          * Limit sampling to a truncated view through the sampler instead. A
          * one-level view disables mip filtering so the min/mag decision can
          * still use the application's original LOD bounds. */
         const bool truncated = view->vk.base_mip_level + view->vk.level_count <
                                view->image->vk.mip_levels;
         mask[1] = truncated && view->vk.level_count > 1 ?
            (view->vk.level_count - 1) << 8 : 0xfff;
         mask[3] = truncated && view->vk.level_count == 1 ?
            ~(3u << 26) : UINT32_MAX;
         const bool packed_stencil = view->vk.format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
                                     view->vk.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
         const struct util_format_description *desc =
            util_format_description(vk_format_to_pipe_format(view->vk.format));
         if (desc->colorspace == UTIL_FORMAT_COLORSPACE_RGB && util_format_is_unorm8(desc))
            mask[2] = LOONGGPU_TEXTURE_UNORM8;
         else if (view->vk.view_type == VK_IMAGE_VIEW_TYPE_3D &&
                  (view->vk.format == VK_FORMAT_R8G8_SNORM ||
                   view->vk.format == VK_FORMAT_R8G8B8A8_SNORM ||
                   view->vk.format == VK_FORMAT_B8G8R8A8_SNORM ||
                   view->vk.format == VK_FORMAT_A8B8G8R8_SNORM_PACK32))
            mask[2] = LCO_ABI_VK_IMAGE_SNORM8_VOLUME;
         else
            mask[2] = packed_stencil ? 0xff : UINT32_MAX;
      }

sampler:;
      const bool combined = record->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
      bool fixed_opaque = true;
      const bool sampled = !fixed || slot_index >= LOONGGPU_TRACKED_SLOTS_PER_SET ||
                           !(fixed->unsampled & BITFIELD_BIT(slot_index));
      if (fixed && sampled && (combined || record->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)) {
         fixed_opaque = loonggpu_fixed_opaque_format((const uint32_t *)slot);
         fixed->incompatible_image |= !fixed_opaque;
      }

      uint32_t *sampler = (uint32_t *)(slot + LOONG_DESCRIPTOR_SAMPLER_OFFSET);
      if (record->sampler_state == LOONGGPU_SAMPLER_ABSENT)
         continue;
      if (record->sampler_state == LOONGGPU_SAMPLER_INVALID) {
         if (uses_border_table && getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: invalid sampler slot=%u type=%u\n",
                    slot_index, record->type);
         valid = false;
         continue;
      }
      memcpy(sampler, record->sampler.words, sizeof(record->sampler.words));
      uint32_t *metadata = (uint32_t *)(slot + LOONGGPU_TEXTURE_MASK_OFFSET);
      metadata[1] |= record->sampler.max_taps << LCO_ABI_VK_SAMPLER_ANISO_SHIFT;
      /* The sampled level and filter are independent of the gradients.
       * Require the whole allocation to have one mip: a view alone need
       * not constrain the hardware descriptor's last level. */
      if (combined && record->view && record->view->image &&
          record->view->image->vk.mip_levels == 1 &&
          record->sampler.max_taps == 1 && record->sampler.same_filter)
         metadata[1] |= LCO_ABI_VK_SAMPLER_FIXED_LEVEL;
      if (record->sampler.non_seamless_cube)
         metadata[1] |= LCO_ABI_VK_SAMPLER_NON_SEAMLESS_CUBE;
      bool opaque = false;
      valid &= loonggpu_sampler_resolve_border(sampler,
         combined ? (const uint32_t *)slot : NULL, uses_border_table, fixed ? &opaque : NULL);
      if (fixed && opaque) {
         fixed->opaque = true;
         if (combined)
            valid &= fixed_opaque;
         else
            fixed->separate_opaque = true;
      }
   }
   return valid;
}

void
loonggpu_descriptor_set_pack_images(struct loonggpu_descriptor_set *set)
{
   if (!set || !set->pool)
      return;
   /* Large tables keep authored image records until the submission snapshot.
    * Repacking every slot on each single-element write would be quadratic. */
   if (!(set->pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT))
      set->pack_failed = !loonggpu_descriptor_pack_images(set, set->table, NULL, NULL, 0);
}

bool
loonggpu_descriptor_state_valid(const struct loonggpu_descriptor_state *state, uint32_t index)
{
   if (index >= LOONGGPU_DESCRIPTOR_SETS)
      return false;
   const struct loonggpu_descriptor_pool *pool = state->pools[index];
   const struct loonggpu_descriptor_set *set = state->sets[index];
   /* Check the pool's live slot before dereferencing a potentially freed set.
    * Pool destruction, like other Vulkan object destruction, requires the
    * application to retire commands referencing that pool first. */
   return pool && pool->generation == state->generations[index] && set &&
      state->slots[index] < pool->max_sets && pool->sets[state->slots[index]] == set &&
      set->serial == state->serials[index] && set->pool == pool;
}

/* LG200 computes the array stride from the mip chain. Sparse array
 * layers can require extra padding to make level 0 independently bindable.
 * For those arrays the snapshot contains a descriptor per view layer. */
static unsigned
sparse_layer_count(const struct loonggpu_descriptor_image_write *record)
{
   const struct loonggpu_image_view *view = record->view;
   if (!view || !view->image ||
       (record->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
        record->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ||
       view->vk.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY ||
       !(view->image->vk.create_flags & VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT))
      return 0;
   const struct loonggpu_image *image = view->image;
   const struct loonggpu_image_level *last = &image->levels[image->vk.mip_levels - 1];
   return last->offset + last->size != image->layer_stride ? view->vk.layer_count : 0;
}

uint32_t
loonggpu_descriptor_set_table_bytes(const struct loonggpu_descriptor_set *set)
{
   if (!set->layout || !set->layout->sparse_slots)
      return set->slot_count * LOONG_DESCRIPTOR_SLOT_SIZE;
   uint64_t slots = set->layout->slot_count + set->layout->sparse_slots;
   for (unsigned i = 0; i < set->slot_count; i++)
      slots += sparse_layer_count(&set->image_writes[i]);
   return MIN2(slots * LOONG_DESCRIPTOR_SLOT_SIZE, LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK + 1u);
}

uint32_t
loonggpu_descriptor_state_table_offsets(
   const struct loonggpu_descriptor_state *state,
   uint32_t offsets[LOONGGPU_DESCRIPTOR_SETS])
{
   uint64_t offset = 0;

   for (uint32_t s = 0; s < LOONGGPU_DESCRIPTOR_SETS; s++) {
      offsets[s] = (uint32_t)offset;
      if (s >= state->count || !state->sets[s])
         continue;
      /* A stale recorded handle must not be dereferenced while sizing: the
       * pool slot/serial check is what pack() turns into a hard failure.  A
       * set that no longer validates contributes no table. */
      if (!loonggpu_descriptor_state_valid(state, s))
         continue;
      offset += loonggpu_descriptor_set_table_bytes(state->sets[s]);
   }
   return (uint32_t)offset;
}

uint32_t
loonggpu_descriptor_state_table_bytes(const struct loonggpu_descriptor_state *state)
{
   uint32_t offsets[LOONGGPU_DESCRIPTOR_SETS];

   return loonggpu_descriptor_state_table_offsets(state, offsets);
}

static bool
loonggpu_descriptor_pack_set(const struct loonggpu_descriptor_state *state, uint32_t s,
                             uint8_t *dst, bool *uses_border_table,
                             struct loonggpu_fixed_border_state *fixed, uint32_t view_index)
{
   const struct loonggpu_descriptor_set *set = state->sets[s];
   const uint32_t bytes = set->slot_count * LOONG_DESCRIPTOR_SLOT_SIZE;
   memcpy(dst, set->table, bytes);
   memset(dst + bytes, 0, loonggpu_descriptor_set_table_bytes(set) - bytes);
   if (fixed) {
      STATIC_ASSERT(LOONGGPU_TRACKED_SLOTS_PER_SET * LOONGGPU_DESCRIPTOR_SETS == 64);
      fixed->unsampled = state->unsampled_slots >> (LOONGGPU_TRACKED_SLOTS_PER_SET * s);
   }
   if (!loonggpu_descriptor_pack_images(set, dst, uses_border_table, fixed, view_index))
      return false;
   if (set->layout && set->layout->sparse_slots) {
      unsigned next_layer = set->layout->slot_count + set->layout->sparse_slots;
      for (unsigned b = 0; b < set->write_count; b++) {
         const struct loonggpu_descriptor_binding *binding = &set->layout->bindings[b];
         if (!binding->sparse_offset)
            continue;
         const struct loonggpu_descriptor_write *write = &set->writes[b];
         for (unsigned e = 0; e < write->count; e++) {
            unsigned slot = binding->slot + e * (1 + binding->extra_planes);
            uint32_t *record = (uint32_t *)(dst + slot * LOONG_DESCRIPTOR_SLOT_SIZE +
                                             binding->sparse_offset);
            const struct loonggpu_descriptor_buffer *element = &write->element_buffers[e];
            const struct loonggpu_image_view *view = set->image_writes[slot].view;
            if (view && view->image && view->image->memory && view->image->memory->residency) {
               const struct loonggpu_vk_bo *map = view->image->memory->residency;
               if (!loong_pack_null_buffer_descriptor(record, map->gpu_va, map->size))
                  return false;
               record[6] = view->vk.base_mip_level;
               record[10] = view->vk.base_array_layer;
               record[14] = view->vk.level_count;
            } else if (element->residency_bytes) {
               if (!loong_pack_null_buffer_descriptor(record, element->residency_gpu_va,
                                                       element->residency_bytes))
                  return false;
               record[6] = write->element_offsets[e];
               record[10] = element->texel_bytes;
               record[14] = 1;
            }
            if (binding->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
                binding->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               record[6] |= (set->image_writes[slot].sampler.sparse_state << 8) |
                            (set->image_writes[slot].sampler.max_taps << 21) |
                            ((uint32_t)set->image_writes[slot].sampler.non_seamless_cube << 26);
            unsigned layers = sparse_layer_count(&set->image_writes[slot]);
            if (layers) {
               if (next_layer + layers > (LCO_ABI_VK_DESCRIPTOR_OFFSET_MASK + 1) /
                                           LOONG_DESCRIPTOR_SLOT_SIZE)
                  return false;
               record[14] |= (next_layer - slot) << 8;
               const uint8_t *src = dst + slot * LOONG_DESCRIPTOR_SLOT_SIZE;
               struct LG200_IMAGE_DESCRIPTOR desc;
               if (!LG200_IMAGE_DESCRIPTOR_unpack((const uint32_t *)src, &desc))
                  return false;
               desc.base_array = desc.last_array = 0;
               for (unsigned l = 0; l < layers; l++) {
                  uint8_t *target = dst + next_layer++ * LOONG_DESCRIPTOR_SLOT_SIZE;
                  memcpy(target, src, LOONG_DESCRIPTOR_SLOT_SIZE);
                  desc.base_address = view->image->gpu_va +
                     (view->vk.base_array_layer + l) * view->image->layer_stride;
                  if (!LG200_IMAGE_DESCRIPTOR_pack((uint32_t *)target, &desc))
                     return false;
               }
            }
         }
      }
   }
   uint32_t offset_index = 0;
   for (uint32_t b = 0; b < set->write_count; b++) {
      const struct loonggpu_descriptor_write *write = &set->writes[b];
      if (!write->dynamic)
         continue;
      if (write->slot >= set->slot_count ||
          write->count > set->slot_count - write->slot)
         return false;
      for (uint32_t e = 0; e < write->count; e++) {
         if (offset_index >= state->dynamic_counts[s] || offset_index >= LOONGGPU_DYNAMIC_DESCRIPTORS)
            return false;
         uint64_t offset = state->dynamic_offsets[s][offset_index++];
         if (!write->elements[e].size)
            continue;
         const struct loonggpu_descriptor_buffer *buffer = &write->element_buffers[e];
         if (offset > buffer->size || write->element_offsets[e] > buffer->size - offset ||
             offset > UINT64_MAX - write->elements[e].address)
            return false;
         uint64_t available = buffer->size - offset - write->element_offsets[e];
         uint64_t range = write->element_ranges[e];
         if (range == VK_WHOLE_SIZE)
            range = available;
         if (range > available)
            return false;
         struct loong_buffer_descriptor moved = write->elements[e];
         moved.address += offset;
         moved.size = MIN2(range, UINT32_MAX);
         if (!loong_pack_buffer_descriptor((uint32_t *)(dst +
               (write->slot + e) * LOONG_DESCRIPTOR_SLOT_SIZE), &moved))
            return false;
      }
   }
   return offset_index == state->dynamic_counts[s];
}

static bool
loonggpu_descriptor_state_pack_tables(const struct loonggpu_descriptor_state *state,
                                      void *tables, size_t tables_size,
                                      bool *uses_border_table,
                                      struct loonggpu_fixed_border_state *fixed,
                                      uint32_t view_index)
{
   if (state->count > LOONGGPU_DESCRIPTOR_SETS)
      return false;
   /* Validate before computing any offset: a stale or freed binding must be
    * rejected without reading the object it used to name. */
   for (uint32_t s = 0; s < state->count; s++)
      if (state->sets[s] && !loonggpu_descriptor_state_valid(state, s))
         return false;
   uint32_t offsets[LOONGGPU_DESCRIPTOR_SETS];
   const uint32_t total = loonggpu_descriptor_state_table_offsets(state, offsets);
   if (total && (!tables || tables_size < total))
      return false;
   for (uint32_t s = 0; s < state->count; s++) {
      const struct loonggpu_descriptor_set *set = state->sets[s];
      const uint32_t set_bytes =
         set ? loonggpu_descriptor_set_table_bytes(set) : 0;
      if (!set || !set_bytes)
         continue;
      uint8_t *dst = (uint8_t *)tables + offsets[s];
      if (!loonggpu_descriptor_state_valid(state, s))
         return false;
      simple_mtx_t *lock = loonggpu_set_descriptor_lock(set);
      simple_mtx_lock(lock);
      bool valid = loonggpu_descriptor_pack_set(state, s, dst, uses_border_table, fixed, view_index);
      simple_mtx_unlock(lock);
      if (!valid) {
         if (uses_border_table && getenv("LOONGGPU_DEBUG"))
            fprintf(stderr, "loonggpu: descriptor pack failed set=%u slots=%u dynamic=%u\n",
                    s, set->slot_count, state->dynamic_counts[s]);
         return false;
      }
   }
   return true;
}

bool
loonggpu_descriptor_state_pack_graphics(const struct loonggpu_descriptor_state *state,
                                        void *tables, size_t tables_size,
                                        bool *uses_border_table, uint32_t view_index)
{
   return loonggpu_descriptor_state_pack_tables(state, tables, tables_size,
                                                uses_border_table, NULL, view_index);
}

bool
loonggpu_descriptor_state_pack(const struct loonggpu_descriptor_state *state,
                              void *tables, size_t tables_size, bool *uses_opaque_border)
{
   struct loonggpu_fixed_border_state fixed = {0};
   bool valid = loonggpu_descriptor_state_pack_tables(state, tables, tables_size, NULL, &fixed, 0);
   if (uses_opaque_border)
      *uses_opaque_border = fixed.opaque;
   return valid && !(fixed.separate_opaque && fixed.incompatible_image);
}

VKAPI_ATTR void VKAPI_CALL
loonggpu_GetDescriptorSetLayoutSupport(
   VkDevice _device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   (void)_device;

   pSupport->supported = VK_TRUE;

   const bool push = pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   const bool update_pool = pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   const uint32_t max_slots = update_pool ? LOONGGPU_UPDATE_AFTER_BIND_SLOTS : LOONGGPU_DESCRIPTOR_SLOTS;
   if (pCreateInfo->flags & ~(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
                                                      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT))
      pSupport->supported = VK_FALSE;
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *flags =
      vk_find_struct_const(pCreateInfo->pNext, DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   if (flags && flags->bindingCount &&
       (flags->bindingCount != pCreateInfo->bindingCount || !flags->pBindingFlags)) {
      pSupport->supported = VK_FALSE;
      flags = NULL;
   }

   const VkDescriptorSetLayoutBinding *variable = NULL;
   uint32_t highest = 0;
   bool has_dynamic = false, updates_after_bind = false;
   uint64_t slots = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      highest = MAX2(highest, b->binding);
      VkDescriptorBindingFlags binding_flags = flags && i < flags->bindingCount ?
         flags->pBindingFlags[i] : 0;
      if (binding_flags & ~(VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                            VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT))
         pSupport->supported = VK_FALSE;
      has_dynamic |= b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                     b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
      if (binding_flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) {
         updates_after_bind = true;
         if (!update_pool || push || b->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            pSupport->supported = VK_FALSE;
      }
      if (push && (binding_flags & VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT))
         pSupport->supported = VK_FALSE;
      if (binding_flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
         if (variable || push || b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
             b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)
            pSupport->supported = VK_FALSE;
         variable = b;
      }
      for (uint32_t j = 0; j < i; j++)
         if (pCreateInfo->pBindings[j].binding == b->binding)
            pSupport->supported = VK_FALSE;
      if (!b->descriptorCount)
         continue;
      if (loonggpu_binding_slots(b) > max_slots) {
         pSupport->supported = VK_FALSE;
         continue;
      }
      slots += (uint64_t)loonggpu_binding_slots(b) * binding_planes(b);
      if (b->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         if (push || slots > max_slots || b->descriptorCount % 4 ||
             b->descriptorCount > LOONGGPU_MAX_INLINE_BLOCK_SIZE)
            pSupport->supported = VK_FALSE;
         continue;
      }
      if ((push && (slots > LOONGGPU_MAX_PUSH_DESCRIPTORS ||
                    b->descriptorType == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                    b->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC)) ||
          slots > max_slots ||
          (!loonggpu_descriptor_type_is_buffer(b->descriptorType) &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLER &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
           b->descriptorType != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
         pSupport->supported = VK_FALSE;
         continue;
      }
      if (b->pImmutableSamplers && (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
          b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
         for (uint32_t j = 0; j < b->descriptorCount; j++) {
            VK_FROM_HANDLE(loonggpu_sampler, sampler, b->pImmutableSamplers[j]);
            uint32_t words[4];
            if (!sampler || sampler->unsupported_extension ||
             (sampler->info.flags & ~VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT) ||
                !loonggpu_sampler_pack_descriptor(sampler, words))
               pSupport->supported = VK_FALSE;
         }
      }
   }

   if ((updates_after_bind && has_dynamic) || (variable && variable->binding != highest))
      pSupport->supported = VK_FALSE;
   VkDescriptorSetVariableDescriptorCountLayoutSupport *limit =
      vk_find_struct(pSupport->pNext, DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (limit) {
      limit->maxVariableDescriptorCount = 0;
      if (pSupport->supported && variable) {
         uint32_t available = (max_slots - slots) / binding_planes(variable) + loonggpu_binding_slots(variable);
         limit->maxVariableDescriptorCount =
            variable->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ?
               (available ? LOONGGPU_MAX_INLINE_BLOCK_SIZE : 0) : available;
      }
   }
}
