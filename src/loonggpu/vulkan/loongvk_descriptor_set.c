/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "util/mesa-blake3.h"
#include "vk_alloc.h"
#include "vk_descriptor_update_template.h"
#include "vk_log.h"
#include "vk_pipeline_layout.h"

static bool
loongvk_descriptor_type_supported(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return true;
   default:
      return false;
   }
}

static bool
loongvk_descriptor_type_supports_update_after_bind(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      return true;
   default:
      return false;
   }
}

static bool
loongvk_binding_has_immutable_samplers(
   const VkDescriptorSetLayoutBinding *binding)
{
   return (binding->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           binding->descriptorType ==
              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
          binding->pImmutableSamplers != NULL;
}

static void
loongvk_hash_sampler(struct mesa_blake3 *ctx,
                     const struct loongvk_sampler_state *state)
{
#define HASH_FIELD(field)                                                     \
   _mesa_blake3_update(ctx, &state->field, sizeof(state->field))
   HASH_FIELD(min_filter);
   HASH_FIELD(mag_filter);
   HASH_FIELD(mipmap_mode);
   HASH_FIELD(address_mode_u);
   HASH_FIELD(address_mode_v);
   HASH_FIELD(address_mode_w);
   HASH_FIELD(border_color);
   HASH_FIELD(compare_enable);
   HASH_FIELD(compare_op);
   HASH_FIELD(unnormalized_coordinates);
   HASH_FIELD(mip_lod_bias);
   HASH_FIELD(min_lod);
   HASH_FIELD(max_lod);
   HASH_FIELD(ycbcr_plane_count);
   if (state->ycbcr_plane_count)
      _mesa_blake3_update(ctx, &state->ycbcr_conversion,
                          sizeof(state->ycbcr_conversion));
#undef HASH_FIELD
}

static uint32_t
loongvk_binding_descriptor_stride(
   const VkDescriptorSetLayoutBinding *binding)
{
   /* A storage-image root entry is a four-slot buffer-descriptor tuple:
    * backing store, width, height, and row pitch.  Reserve the complete
    * physical span so the next API binding cannot alias its metadata.
    *
    * A storage texel buffer reserves the same span: slots one and two carry
    * the runtime texel block size and texel count a formatless typed-buffer
    * access needs (see LOONGVK_TEXEL_BUFFER_*_OFFSET); a formatted access
    * ignores them. */
   if (binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
       binding->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
      return 4;

   uint32_t stride = 1;
   if (!loongvk_binding_has_immutable_samplers(binding))
      return stride;

   for (uint32_t i = 0; i < binding->descriptorCount; i++) {
      VK_FROM_HANDLE(loongvk_sampler, sampler,
                     binding->pImmutableSamplers[i]);
      stride = MAX2(stride, sampler->state.ycbcr_plane_count);
   }
   return stride;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateDescriptorSetLayout(
   VkDevice device_handle,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorSetLayout *pSetLayout)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);

   const VkDescriptorSetLayoutCreateFlags supported_layout_flags =
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   const bool push_layout =
      pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   if ((pCreateInfo->flags & ~supported_layout_flags) ||
       (push_layout &&
        (pCreateInfo->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT)))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(
         pCreateInfo->pNext,
         DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   if (binding_flags &&
       binding_flags->bindingCount != pCreateInfo->bindingCount)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   uint32_t binding_count = 0;
   uint32_t highest_binding = 0;
   uint32_t variable_binding = UINT32_MAX;
   uint32_t immutable_sampler_count = 0;
   uint32_t descriptor_count = 0;
   uint32_t api_descriptor_count = 0;
   uint32_t dynamic_descriptor_count = 0;
   uint32_t inline_uniform_size = 0;
   uint32_t inline_uniform_block_count = 0;
   bool layout_update_while_pending = false;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];
      const VkDescriptorBindingFlags flags =
         binding_flags ? binding_flags->pBindingFlags[i] : 0;
      const uint32_t stride = loongvk_binding_descriptor_stride(binding);
      const bool inline_uniform =
         binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      const uint32_t array_size = inline_uniform ? 1 : binding->descriptorCount;
      const uint32_t api_count = inline_uniform ? 1 : binding->descriptorCount;
      if (!loongvk_descriptor_type_supported(binding->descriptorType) ||
          (push_layout &&
           (flags & (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))) ||
          (flags & ~(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)) ||
          ((flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
           (!(pCreateInfo->flags &
              VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) ||
            !loongvk_descriptor_type_supports_update_after_bind(
               binding->descriptorType))) ||
          binding->binding == UINT32_MAX ||
          api_count >
             (LOONGVK_MAX_DESCRIPTORS_PER_SET -
                MIN2(api_descriptor_count, LOONGVK_MAX_DESCRIPTORS_PER_SET)) ||
          array_size >
             (LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET -
                MIN2(descriptor_count, LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET)) /
                stride ||
          (vk_descriptor_type_is_dynamic(binding->descriptorType) &&
           binding->descriptorCount >
              LOONGVK_MAX_DYNAMIC_OFFSETS -
                 MIN2(dynamic_descriptor_count,
                      LOONGVK_MAX_DYNAMIC_OFFSETS)) ||
          (inline_uniform &&
           ((!binding->descriptorCount &&
             !(flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) ||
            (binding->descriptorCount & 3) ||
            binding->descriptorCount >
               LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE ||
            inline_uniform_size + binding->descriptorCount >
               LOONGVK_INLINE_UNIFORM_SET_STRIDE ||
            inline_uniform_block_count >=
               LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET)) ||
          ((flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) &&
           ((binding->descriptorType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
             !binding->descriptorCount) ||
            variable_binding != UINT32_MAX ||
            vk_descriptor_type_is_dynamic(binding->descriptorType) ||
            loongvk_binding_has_immutable_samplers(binding))))
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      if (flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)
         variable_binding = binding->binding;
      layout_update_while_pending |=
         flags & (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                  VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT);
      api_descriptor_count += api_count;
      descriptor_count += array_size * stride;
      if (vk_descriptor_type_is_dynamic(binding->descriptorType))
         dynamic_descriptor_count += binding->descriptorCount;
      if (inline_uniform) {
         inline_uniform_size += binding->descriptorCount;
         inline_uniform_block_count++;
      }

      binding_count = MAX2(binding_count, binding->binding + 1);
      highest_binding = MAX2(highest_binding, binding->binding);
      if (loongvk_binding_has_immutable_samplers(binding)) {
         if (binding->descriptorCount > UINT32_MAX - immutable_sampler_count)
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         immutable_sampler_count += binding->descriptorCount;
      }
   }
   if (variable_binding != UINT32_MAX && variable_binding != highest_binding)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   if (push_layout &&
       (api_descriptor_count > LOONGVK_MAX_PUSH_DESCRIPTORS ||
        dynamic_descriptor_count || variable_binding != UINT32_MAX))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct loongvk_descriptor_set_layout, layout, 1);
   VK_MULTIALLOC_DECL(&ma, struct loongvk_descriptor_set_binding_layout,
                      bindings, binding_count);
   VK_MULTIALLOC_DECL(&ma, struct loongvk_sampler_state, immutable_samplers,
                      immutable_sampler_count);
   if (!vk_descriptor_set_layout_multizalloc(&device->vk, &ma, pCreateInfo))
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->binding_count = binding_count;
   layout->api_descriptor_count = api_descriptor_count;
   layout->variable_descriptor_binding = variable_binding;
   layout->host_update_while_pending = layout_update_while_pending;
   struct loongvk_sampler_state *next_immutable = immutable_samplers;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding = &pCreateInfo->pBindings[i];
      const VkDescriptorBindingFlags flags =
         binding_flags ? binding_flags->pBindingFlags[i] : 0;
      struct loongvk_descriptor_set_binding_layout *bind =
         &layout->binding[binding->binding];

      bind->type = binding->descriptorType;
      bind->stages = binding->stageFlags;
      bind->flags = flags;
      bind->array_size = binding->descriptorType ==
                            VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
                           ? 1
                           : binding->descriptorCount;
      bind->descriptor_stride = loongvk_binding_descriptor_stride(binding);
      if (binding->descriptorType ==
          VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         bind->inline_uniform_size = binding->descriptorCount;
         bind->inline_uniform_offset = layout->inline_uniform_size;
         layout->inline_uniform_size += binding->descriptorCount;
         layout->inline_uniform_block_count++;
      }
      if (loongvk_binding_has_immutable_samplers(binding)) {
         bind->immutable_samplers = next_immutable;
         for (uint32_t j = 0; j < binding->descriptorCount; j++) {
            VK_FROM_HANDLE(loongvk_sampler, sampler,
                           binding->pImmutableSamplers[j]);
            next_immutable[j] = sampler->state;
         }
         next_immutable += binding->descriptorCount;
      }
   }

   uint32_t dynamic_count = 0;
   for (uint32_t b = 0; b < binding_count; b++) {
      struct loongvk_descriptor_set_binding_layout *bind =
         &layout->binding[b];
      if (!bind->array_size)
         continue;
      if (bind->array_size >
          (UINT32_MAX - layout->descriptor_count) / bind->descriptor_stride) {
         vk_descriptor_set_layout_unref(&device->vk, &layout->vk);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      bind->descriptor_index = layout->descriptor_count;
      layout->descriptor_count += bind->array_size * bind->descriptor_stride;
      if (vk_descriptor_type_is_dynamic(bind->type)) {
         bind->dynamic_offset_index = dynamic_count;
         dynamic_count += bind->array_size;
      }
      if (bind->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
         layout->type_count[bind->type] += bind->array_size;
   }
   layout->vk.dynamic_descriptor_count = dynamic_count;

   struct mesa_blake3 ctx;
   _mesa_blake3_init(&ctx);
   _mesa_blake3_update(&ctx, &layout->binding_count,
                       sizeof(layout->binding_count));
   _mesa_blake3_update(&ctx, &layout->descriptor_count,
                       sizeof(layout->descriptor_count));
   _mesa_blake3_update(&ctx, &layout->api_descriptor_count,
                       sizeof(layout->api_descriptor_count));
   _mesa_blake3_update(&ctx, &layout->inline_uniform_size,
                       sizeof(layout->inline_uniform_size));
   _mesa_blake3_update(&ctx, &layout->inline_uniform_block_count,
                       sizeof(layout->inline_uniform_block_count));
   _mesa_blake3_update(&ctx, &layout->variable_descriptor_binding,
                       sizeof(layout->variable_descriptor_binding));
   _mesa_blake3_update(&ctx, &layout->host_update_while_pending,
                       sizeof(layout->host_update_while_pending));
   for (uint32_t b = 0; b < binding_count; b++) {
      const struct loongvk_descriptor_set_binding_layout *bind =
         &layout->binding[b];
      _mesa_blake3_update(&ctx, &bind->type, sizeof(bind->type));
      _mesa_blake3_update(&ctx, &bind->stages, sizeof(bind->stages));
      _mesa_blake3_update(&ctx, &bind->flags, sizeof(bind->flags));
      _mesa_blake3_update(&ctx, &bind->array_size, sizeof(bind->array_size));
      _mesa_blake3_update(&ctx, &bind->descriptor_index,
                          sizeof(bind->descriptor_index));
      _mesa_blake3_update(&ctx, &bind->descriptor_stride,
                          sizeof(bind->descriptor_stride));
      _mesa_blake3_update(&ctx, &bind->dynamic_offset_index,
                          sizeof(bind->dynamic_offset_index));
      _mesa_blake3_update(&ctx, &bind->inline_uniform_size,
                          sizeof(bind->inline_uniform_size));
      _mesa_blake3_update(&ctx, &bind->inline_uniform_offset,
                          sizeof(bind->inline_uniform_offset));
      if (bind->immutable_samplers) {
         for (uint32_t i = 0; i < bind->array_size; i++)
            loongvk_hash_sampler(&ctx, &bind->immutable_samplers[i]);
      }
   }
   _mesa_blake3_final(&ctx, layout->vk.blake3);

   *pSetLayout = loongvk_descriptor_set_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_GetDescriptorSetLayoutSupport(
   VkDevice device_handle,
   const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
   VkDescriptorSetLayoutSupport *pSupport)
{
   const VkDescriptorSetLayoutCreateFlags supported_layout_flags =
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT |
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   const bool push_layout =
      pCreateInfo->flags & VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
   pSupport->supported =
      !(pCreateInfo->flags & ~supported_layout_flags) &&
      !(push_layout &&
        (pCreateInfo->flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT));
   const VkDescriptorSetLayoutBindingFlagsCreateInfo *binding_flags =
      vk_find_struct_const(
         pCreateInfo->pNext,
         DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO);
   if (binding_flags &&
       binding_flags->bindingCount != pCreateInfo->bindingCount)
      pSupport->supported = false;
   uint32_t descriptor_count = 0;
   uint32_t api_descriptor_count = 0;
   uint32_t dynamic_descriptor_count = 0;
   uint32_t highest_binding = 0;
   uint32_t variable_binding = UINT32_MAX;
   uint32_t variable_max = 0;
   uint32_t inline_uniform_size = 0;
   uint32_t inline_uniform_block_count = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *binding =
         &pCreateInfo->pBindings[i];
      const VkDescriptorBindingFlags flags =
         binding_flags &&
               binding_flags->bindingCount == pCreateInfo->bindingCount
            ? binding_flags->pBindingFlags[i]
            : 0;
      const uint32_t stride = loongvk_binding_descriptor_stride(binding);
      const bool inline_uniform =
         binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK;
      const uint32_t array_size = inline_uniform ? 1 : binding->descriptorCount;
      const uint32_t api_count = inline_uniform ? 1 : binding->descriptorCount;
      if (!loongvk_descriptor_type_supported(binding->descriptorType) ||
          (push_layout &&
           (flags & (VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))) ||
          (flags & ~(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                     VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                     VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT)) ||
          ((flags & VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT) &&
           (!(pCreateInfo->flags &
              VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) ||
            !loongvk_descriptor_type_supports_update_after_bind(
               binding->descriptorType))) ||
          binding->binding == UINT32_MAX ||
          api_count >
             (LOONGVK_MAX_DESCRIPTORS_PER_SET -
                MIN2(api_descriptor_count, LOONGVK_MAX_DESCRIPTORS_PER_SET)) ||
          array_size >
             (LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET -
                MIN2(descriptor_count, LOONGVK_MAX_DESCRIPTOR_SLOTS_PER_SET)) /
                stride ||
          (vk_descriptor_type_is_dynamic(binding->descriptorType) &&
           binding->descriptorCount >
              LOONGVK_MAX_DYNAMIC_OFFSETS -
                 MIN2(dynamic_descriptor_count,
                      LOONGVK_MAX_DYNAMIC_OFFSETS)) ||
          (inline_uniform &&
           ((!binding->descriptorCount &&
             !(flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT)) ||
            (binding->descriptorCount & 3) ||
            binding->descriptorCount >
               LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE ||
            inline_uniform_size + binding->descriptorCount >
               LOONGVK_INLINE_UNIFORM_SET_STRIDE ||
            inline_uniform_block_count >=
               LOONGVK_MAX_INLINE_UNIFORM_BLOCKS_PER_SET)) ||
          ((flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) &&
           ((binding->descriptorType != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
             !binding->descriptorCount) ||
            variable_binding != UINT32_MAX ||
            vk_descriptor_type_is_dynamic(binding->descriptorType) ||
            loongvk_binding_has_immutable_samplers(binding)))) {
         pSupport->supported = false;
      } else {
         api_descriptor_count += api_count;
         descriptor_count += array_size * stride;
         if (vk_descriptor_type_is_dynamic(binding->descriptorType))
            dynamic_descriptor_count += binding->descriptorCount;
         if (inline_uniform) {
            inline_uniform_size += binding->descriptorCount;
            inline_uniform_block_count++;
         }
      }
      if (flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
         variable_binding = binding->binding;
         variable_max =
            binding->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
               ? LOONGVK_MAX_INLINE_UNIFORM_BLOCK_SIZE
               : binding->descriptorCount;
      }
      highest_binding = MAX2(highest_binding, binding->binding);
   }
   if (variable_binding != UINT32_MAX && variable_binding != highest_binding) {
      pSupport->supported = false;
      variable_max = 0;
   }
   if (push_layout &&
       (api_descriptor_count > LOONGVK_MAX_PUSH_DESCRIPTORS ||
        dynamic_descriptor_count || variable_binding != UINT32_MAX)) {
      pSupport->supported = false;
      variable_max = 0;
   }

   VkDescriptorSetVariableDescriptorCountLayoutSupport *variable =
      vk_find_struct(pSupport->pNext,
                     DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT);
   if (variable)
      variable->maxVariableDescriptorCount =
         pSupport->supported ? variable_max : 0;
}

static void
loongvk_descriptor_set_destroy(struct loongvk_device *device,
                               struct loongvk_descriptor_set *set)
{
   struct loongvk_descriptor_pool *pool = set->pool;
   for (uint32_t type = 0; type < LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT; type++) {
      const uint32_t count = loongvk_descriptor_set_type_count(set, type);
      assert(pool->used[type] >= count);
      pool->used[type] -= count;
   }
   const uint32_t inline_uniform_size =
      loongvk_descriptor_set_inline_uniform_size(set);
   assert(pool->inline_uniform_used >= inline_uniform_size);
   assert(pool->inline_uniform_block_count >=
          set->layout->inline_uniform_block_count);
   pool->inline_uniform_used -= inline_uniform_size;
   pool->inline_uniform_block_count -=
      set->layout->inline_uniform_block_count;
   assert(pool->set_count > 0);
   pool->set_count--;
   list_del(&set->link);
   simple_mtx_destroy(&set->update_mutex);
   vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_object_free(&device->vk, NULL, set);
}

static void
loongvk_descriptor_pool_destroy(struct loongvk_device *device,
                                const VkAllocationCallbacks *allocator,
                                struct loongvk_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct loongvk_descriptor_set, set, &pool->sets,
                            link)
      loongvk_descriptor_set_destroy(device, set);
   vk_object_free(&device->vk, allocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateDescriptorPool(VkDevice device_handle,
                             const VkDescriptorPoolCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkDescriptorPool *pDescriptorPool)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   const VkDescriptorPoolCreateFlags supported_pool_flags =
      VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT |
      VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
   if (pCreateInfo->flags & ~supported_pool_flags)
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
   struct loongvk_descriptor_pool *pool =
      vk_object_zalloc(&device->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   list_inithead(&pool->sets);
   pool->flags = pCreateInfo->flags;
   pool->max_sets = pCreateInfo->maxSets;
   const VkDescriptorPoolInlineUniformBlockCreateInfo *inline_info =
      vk_find_struct_const(
         pCreateInfo->pNext,
         DESCRIPTOR_POOL_INLINE_UNIFORM_BLOCK_CREATE_INFO);
   if (inline_info)
      pool->max_inline_uniform_blocks =
         inline_info->maxInlineUniformBlockBindings;
   for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
      VkDescriptorType type = pCreateInfo->pPoolSizes[i].type;
      const uint32_t count = pCreateInfo->pPoolSizes[i].descriptorCount;
      if (!loongvk_descriptor_type_supported(type)) {
         vk_object_free(&device->vk, pAllocator, pool);
         return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);
      }
      if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         if (count > UINT32_MAX - pool->inline_uniform_capacity) {
            vk_object_free(&device->vk, pAllocator, pool);
            return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         pool->inline_uniform_capacity += count;
         continue;
      }
      if (count > UINT32_MAX - pool->capacity[type]) {
         vk_object_free(&device->vk, pAllocator, pool);
         return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      pool->capacity[type] += count;
   }

   *pDescriptorPool = loongvk_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroyDescriptorPool(VkDevice device_handle,
                              VkDescriptorPool pool_handle,
                              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_descriptor_pool, pool, pool_handle);
   if (pool)
      loongvk_descriptor_pool_destroy(device, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_ResetDescriptorPool(VkDevice device_handle,
                            VkDescriptorPool pool_handle,
                            VkDescriptorPoolResetFlags flags)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_descriptor_pool, pool, pool_handle);
   list_for_each_entry_safe(struct loongvk_descriptor_set, set, &pool->sets,
                            link)
      loongvk_descriptor_set_destroy(device, set);
   return VK_SUCCESS;
}

static VkResult
loongvk_descriptor_set_create(struct loongvk_device *device,
                              struct loongvk_descriptor_pool *pool,
                              struct loongvk_descriptor_set_layout *layout,
                              uint32_t variable_descriptor_count,
                              struct loongvk_descriptor_set **set_out)
{
   if ((!loongvk_descriptor_layout_has_variable_count(layout) &&
        variable_descriptor_count) ||
       (loongvk_descriptor_layout_has_variable_count(layout) &&
        ((layout->binding[layout->variable_descriptor_binding].type ==
             VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
          ((variable_descriptor_count & 3) ||
           variable_descriptor_count >
              layout->binding[layout->variable_descriptor_binding]
                 .inline_uniform_size)) ||
         (layout->binding[layout->variable_descriptor_binding].type !=
             VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK &&
          variable_descriptor_count >
             layout->binding[layout->variable_descriptor_binding].array_size))))
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   if ((layout->vk.flags &
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT) &&
       !(pool->flags & VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT))
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   if (pool->set_count >= pool->max_sets)
      return VK_ERROR_OUT_OF_POOL_MEMORY;
   uint32_t inline_uniform_size = layout->inline_uniform_size;
   if (loongvk_descriptor_layout_has_variable_count(layout)) {
      const struct loongvk_descriptor_set_binding_layout *variable =
         &layout->binding[layout->variable_descriptor_binding];
      if (variable->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         assert(inline_uniform_size >= variable->inline_uniform_size);
         inline_uniform_size -= variable->inline_uniform_size;
         inline_uniform_size += variable_descriptor_count;
      }
   }
   for (uint32_t type = 0; type < LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT; type++) {
      uint32_t count = layout->type_count[type];
      if (loongvk_descriptor_layout_has_variable_count(layout) &&
          layout->binding[layout->variable_descriptor_binding].type == type) {
         count -= layout->binding[layout->variable_descriptor_binding].array_size -
                  variable_descriptor_count;
      }
      if (count >
          pool->capacity[type] - pool->used[type])
         return VK_ERROR_OUT_OF_POOL_MEMORY;
   }
   if (inline_uniform_size >
          pool->inline_uniform_capacity - pool->inline_uniform_used ||
       layout->inline_uniform_block_count >
          pool->max_inline_uniform_blocks -
             pool->inline_uniform_block_count)
      return VK_ERROR_OUT_OF_POOL_MEMORY;

   size_t size = sizeof(struct loongvk_descriptor_set);
   if (layout->descriptor_count >
       (SIZE_MAX - size) / sizeof(struct loongvk_descriptor))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size += layout->descriptor_count * sizeof(struct loongvk_descriptor);
   if (layout->inline_uniform_size > SIZE_MAX - size)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size += layout->inline_uniform_size;

   struct loongvk_descriptor_set *set =
      vk_object_zalloc(&device->vk, NULL, size, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   if (!set)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   set->pool = pool;
   set->layout = container_of(vk_descriptor_set_layout_ref(&layout->vk),
                              struct loongvk_descriptor_set_layout, vk);
   set->variable_descriptor_count = variable_descriptor_count;
   simple_mtx_init(&set->update_mutex, mtx_plain);
   for (uint32_t b = 0; b < layout->binding_count; b++) {
      const struct loongvk_descriptor_set_binding_layout *bind =
         &layout->binding[b];
      const uint32_t array_size =
         loongvk_descriptor_set_binding_array_size(set, b);
      for (uint32_t i = 0; i < array_size; i++) {
         for (uint32_t plane = 0; plane < bind->descriptor_stride; plane++) {
            struct loongvk_descriptor *descriptor =
               &set->descriptors[bind->descriptor_index +
                                 i * bind->descriptor_stride + plane];
            descriptor->type = bind->type;
            descriptor->image.plane = plane;
            if (bind->immutable_samplers) {
               descriptor->image.sampler = bind->immutable_samplers[i];
               descriptor->image.sampler_valid = true;
            }
         }
      }
   }

   for (uint32_t type = 0; type < LOONGVK_CORE_DESCRIPTOR_TYPE_COUNT; type++)
      pool->used[type] += loongvk_descriptor_set_type_count(set, type);
   pool->inline_uniform_used += inline_uniform_size;
   pool->inline_uniform_block_count += layout->inline_uniform_block_count;
   pool->set_count++;
   list_addtail(&set->link, &pool->sets);
   *set_out = set;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_AllocateDescriptorSets(
   VkDevice device_handle,
   const VkDescriptorSetAllocateInfo *pAllocateInfo,
   VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_descriptor_pool, pool,
                  pAllocateInfo->descriptorPool);
   const VkDescriptorSetVariableDescriptorCountAllocateInfo *variable_counts =
      vk_find_struct_const(
         pAllocateInfo->pNext,
         DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO);

   uint32_t i = 0;
   VkResult result = VK_SUCCESS;
   for (; i < pAllocateInfo->descriptorSetCount; i++) {
      VK_FROM_HANDLE(loongvk_descriptor_set_layout, layout,
                     pAllocateInfo->pSetLayouts[i]);
      const uint32_t variable_count =
         loongvk_descriptor_layout_has_variable_count(layout) &&
               variable_counts && i < variable_counts->descriptorSetCount
            ? variable_counts->pDescriptorCounts[i]
            : 0;
      struct loongvk_descriptor_set *set;
      result = loongvk_descriptor_set_create(device, pool, layout,
                                             variable_count, &set);
      if (result != VK_SUCCESS)
         break;
      pDescriptorSets[i] = loongvk_descriptor_set_to_handle(set);
   }

   if (result != VK_SUCCESS) {
      for (uint32_t j = 0; j < i; j++) {
         VK_FROM_HANDLE(loongvk_descriptor_set, set, pDescriptorSets[j]);
         loongvk_descriptor_set_destroy(device, set);
      }
      for (uint32_t j = 0; j < pAllocateInfo->descriptorSetCount; j++)
         pDescriptorSets[j] = VK_NULL_HANDLE;
      return vk_error(device, result);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_FreeDescriptorSets(VkDevice device_handle,
                           VkDescriptorPool pool_handle,
                           uint32_t descriptorSetCount,
                           const VkDescriptorSet *pDescriptorSets)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      VK_FROM_HANDLE(loongvk_descriptor_set, set, pDescriptorSets[i]);
      if (set)
         loongvk_descriptor_set_destroy(device, set);
   }
   return VK_SUCCESS;
}

static struct loongvk_descriptor *
loongvk_descriptor_for_update(struct loongvk_descriptor_set *set,
                              uint32_t binding, uint32_t element,
                              VkDescriptorType type,
                              const struct loongvk_descriptor_set_binding_layout
                                 **resolved_binding,
                              uint32_t *resolved_element)
{
   while (binding < set->layout->binding_count) {
      const struct loongvk_descriptor_set_binding_layout *bind =
         &set->layout->binding[binding];
      const uint32_t array_size =
         loongvk_descriptor_set_binding_array_size(set, binding);
      if (element < array_size) {
         assert(bind->type == type);
         if (resolved_binding)
            *resolved_binding = bind;
         if (resolved_element)
            *resolved_element = element;
         return &set->descriptors[bind->descriptor_index +
                                  element * bind->descriptor_stride];
      }
      element -= array_size;
      binding++;
   }
   UNREACHABLE("descriptor update exceeds set layout");
}

static bool
loongvk_inline_uniform_write(struct loongvk_descriptor_set *set,
                             uint32_t binding, uint32_t offset,
                             uint32_t size, const uint8_t *src)
{
   while (size) {
      if (binding >= set->layout->binding_count)
         return false;

      const struct loongvk_descriptor_set_binding_layout *bind =
         &set->layout->binding[binding];
      const uint32_t inline_uniform_size =
         bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
            ? loongvk_descriptor_set_binding_inline_uniform_size(set, binding)
            : 0;
      if (bind->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ||
          offset >= inline_uniform_size) {
         if (bind->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ||
             offset > inline_uniform_size)
            return false;
         offset -= inline_uniform_size;
         binding++;
         continue;
      }

      const uint32_t count =
         MIN2(size, inline_uniform_size - offset);
      uint8_t *dst = loongvk_descriptor_set_inline_uniform_data(set) +
                     bind->inline_uniform_offset + offset;
      memcpy(dst, src, count);
      src += count;
      size -= count;
      binding++;
      offset = 0;
   }
   return true;
}

static bool
loongvk_inline_uniform_read(const struct loongvk_descriptor_set *set,
                            uint32_t binding, uint32_t offset, uint32_t size,
                            uint8_t *dst)
{
   while (size) {
      if (binding >= set->layout->binding_count)
         return false;

      const struct loongvk_descriptor_set_binding_layout *bind =
         &set->layout->binding[binding];
      const uint32_t inline_uniform_size =
         bind->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK
            ? loongvk_descriptor_set_binding_inline_uniform_size(set, binding)
            : 0;
      if (bind->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ||
          offset >= inline_uniform_size) {
         if (bind->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK ||
             offset > inline_uniform_size)
            return false;
         offset -= inline_uniform_size;
         binding++;
         continue;
      }

      const uint32_t count =
         MIN2(size, inline_uniform_size - offset);
      const uint8_t *src =
         loongvk_descriptor_set_inline_uniform_data_const(set) +
         bind->inline_uniform_offset + offset;
      memcpy(dst, src, count);
      dst += count;
      size -= count;
      binding++;
      offset = 0;
   }
   return true;
}

static void
loongvk_write_image_descriptor(struct loongvk_descriptor *descriptor,
                               const VkDescriptorImageInfo *info,
                               bool write_image, bool write_sampler)
{
   if (write_image) {
      descriptor->image.view =
         loongvk_image_view_from_handle(info->imageView);
      descriptor->image.layout = info->imageLayout;
   }
   if (write_sampler && info->sampler != VK_NULL_HANDLE) {
      struct loongvk_sampler *sampler =
         loongvk_sampler_from_handle(info->sampler);
      descriptor->image.sampler = sampler->state;
      descriptor->image.sampler_valid = true;
   }
}

static void
loongvk_propagate_image_descriptor(
   struct loongvk_descriptor_set *set,
   const struct loongvk_descriptor_set_binding_layout *bind,
   uint32_t element)
{
   struct loongvk_descriptor *first =
      &set->descriptors[bind->descriptor_index +
                        element * bind->descriptor_stride];
   for (uint32_t plane = 1; plane < bind->descriptor_stride; plane++) {
      struct loongvk_descriptor *descriptor = first + plane;
      *descriptor = *first;
      descriptor->image.plane = plane;
   }
}

static void
loongvk_write_buffer_descriptor(struct loongvk_descriptor *descriptor,
                                const VkDescriptorBufferInfo *info)
{
   struct loongvk_buffer *buffer = loongvk_buffer_from_handle(info->buffer);
   descriptor->buffer.buffer = buffer;
   descriptor->buffer.offset = info->offset;
   if (!buffer) {
      /* Null descriptors are represented by a zero-length range so the
       * submit path leaves the hardware descriptor zeroed. */
      descriptor->buffer.range = 0;
      return;
   }
   descriptor->buffer.range =
      info->range == VK_WHOLE_SIZE ? buffer->vk.size - info->offset
                                   : info->range;
}

static void
loongvk_write_texel_buffer_descriptor(struct loongvk_descriptor *descriptor,
                                      VkBufferView view_handle)
{
   descriptor->texel_buffer.view =
      loongvk_buffer_view_from_handle(view_handle);
}

static void
loongvk_descriptor_set_write(struct loongvk_descriptor_set *set,
                             const VkWriteDescriptorSet *write)
{
   if (write->descriptorType == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
      const VkWriteDescriptorSetInlineUniformBlock *inline_write =
         vk_find_struct_const(write->pNext,
                              WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK);
      if (!inline_write || inline_write->dataSize != write->descriptorCount)
         return;
      loongvk_descriptor_set_lock(set);
      loongvk_inline_uniform_write(set, write->dstBinding,
                                   write->dstArrayElement,
                                   write->descriptorCount,
                                   inline_write->pData);
      loongvk_descriptor_set_unlock(set);
      return;
   }

   loongvk_descriptor_set_lock(set);
   for (uint32_t i = 0; i < write->descriptorCount; i++) {
      const struct loongvk_descriptor_set_binding_layout *bind;
      uint32_t element;
      struct loongvk_descriptor *descriptor = loongvk_descriptor_for_update(
         set, write->dstBinding, write->dstArrayElement + i,
         write->descriptorType, &bind, &element);
      switch (write->descriptorType) {
      case VK_DESCRIPTOR_TYPE_SAMPLER:
         loongvk_write_image_descriptor(descriptor, &write->pImageInfo[i],
                                        false, !bind->immutable_samplers);
         break;
      case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         loongvk_write_image_descriptor(descriptor, &write->pImageInfo[i],
                                        true, !bind->immutable_samplers);
         break;
      case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
      case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
      case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
         loongvk_write_image_descriptor(descriptor, &write->pImageInfo[i],
                                        true, false);
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
         loongvk_write_texel_buffer_descriptor(descriptor,
                                                write->pTexelBufferView[i]);
         break;
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
      case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         loongvk_write_buffer_descriptor(descriptor, &write->pBufferInfo[i]);
         break;
      default:
         UNREACHABLE("unsupported descriptor write type");
      }
      if (write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
          write->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
          write->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
          write->descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
          write->descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
         loongvk_propagate_image_descriptor(set, bind, element);
   }
   loongvk_descriptor_set_unlock(set);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_UpdateDescriptorSets(VkDevice device_handle,
                             uint32_t descriptorWriteCount,
                             const VkWriteDescriptorSet *pDescriptorWrites,
                             uint32_t descriptorCopyCount,
                             const VkCopyDescriptorSet *pDescriptorCopies)
{
   for (uint32_t w = 0; w < descriptorWriteCount; w++) {
      VK_FROM_HANDLE(loongvk_descriptor_set, set,
                     pDescriptorWrites[w].dstSet);
      loongvk_descriptor_set_write(set, &pDescriptorWrites[w]);
   }

   for (uint32_t c = 0; c < descriptorCopyCount; c++) {
      const VkCopyDescriptorSet *copy = &pDescriptorCopies[c];
      VK_FROM_HANDLE(loongvk_descriptor_set, src, copy->srcSet);
      VK_FROM_HANDLE(loongvk_descriptor_set, dst, copy->dstSet);
      struct loongvk_descriptor_set *first =
         (uintptr_t)src < (uintptr_t)dst ? src : dst;
      struct loongvk_descriptor_set *second =
         (uintptr_t)src < (uintptr_t)dst ? dst : src;
      loongvk_descriptor_set_lock(first);
      if (second != first)
         loongvk_descriptor_set_lock(second);
      VkDescriptorType type = src->layout->binding[copy->srcBinding].type;
      if (type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         uint8_t data[LOONGVK_INLINE_UNIFORM_SET_STRIDE];
         if (copy->descriptorCount > sizeof(data) ||
             !loongvk_inline_uniform_read(src, copy->srcBinding,
                                          copy->srcArrayElement,
                                          copy->descriptorCount, data) ||
             !loongvk_inline_uniform_write(dst, copy->dstBinding,
                                            copy->dstArrayElement,
                                            copy->descriptorCount, data))
            goto copy_done;
         goto copy_done;
      }
      for (uint32_t i = 0; i < copy->descriptorCount; i++) {
         struct loongvk_descriptor *src_descriptor =
            loongvk_descriptor_for_update(src, copy->srcBinding,
                                           copy->srcArrayElement + i, type,
                                           NULL, NULL);
         const struct loongvk_descriptor_set_binding_layout *dst_bind;
         uint32_t dst_element;
         struct loongvk_descriptor *dst_descriptor =
            loongvk_descriptor_for_update(dst, copy->dstBinding,
                                           copy->dstArrayElement + i, type,
                                           &dst_bind, &dst_element);
         *dst_descriptor = *src_descriptor;
         if (dst_bind->immutable_samplers) {
            dst_descriptor->image.sampler =
               dst_bind->immutable_samplers[dst_element];
            dst_descriptor->image.sampler_valid = true;
         }
         loongvk_propagate_image_descriptor(dst, dst_bind, dst_element);
      }
copy_done:
      if (second != first)
         loongvk_descriptor_set_unlock(second);
      loongvk_descriptor_set_unlock(first);
   }
}

static void
loongvk_descriptor_set_update_template(
   struct loongvk_descriptor_set *set,
   const struct vk_descriptor_update_template *update_template,
   const void *data)
{
   loongvk_descriptor_set_lock(set);
   for (uint32_t e = 0; e < update_template->entry_count; e++) {
      const struct vk_descriptor_template_entry *entry =
         &update_template->entries[e];
      if (entry->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
         loongvk_inline_uniform_write(
            set, entry->binding, entry->array_element, entry->array_count,
            (const uint8_t *)data + entry->offset);
         continue;
      }
      for (uint32_t i = 0; i < entry->array_count; i++) {
         const uint8_t *source = (const uint8_t *)data + entry->offset +
                                 (size_t)i * entry->stride;
         const struct loongvk_descriptor_set_binding_layout *bind;
         uint32_t element;
         struct loongvk_descriptor *descriptor = loongvk_descriptor_for_update(
            set, entry->binding, entry->array_element + i, entry->type, &bind,
            &element);

         switch (entry->type) {
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: {
            VkDescriptorImageInfo info;
            memcpy(&info, source, sizeof(info));
            loongvk_write_image_descriptor(
               descriptor, &info,
               entry->type != VK_DESCRIPTOR_TYPE_SAMPLER,
               entry->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                  entry->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                  entry->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT &&
                  !bind->immutable_samplers);
            break;
         }
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
            VkBufferView view;
            memcpy(&view, source, sizeof(view));
            loongvk_write_texel_buffer_descriptor(descriptor, view);
            break;
         }
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: {
            VkDescriptorBufferInfo info;
            memcpy(&info, source, sizeof(info));
            loongvk_write_buffer_descriptor(descriptor, &info);
            break;
         }
         default:
            UNREACHABLE("unsupported descriptor template type");
         }
         if (entry->type == VK_DESCRIPTOR_TYPE_SAMPLER ||
             entry->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
             entry->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
             entry->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
             entry->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            loongvk_propagate_image_descriptor(set, bind, element);
      }
   }
   loongvk_descriptor_set_unlock(set);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_UpdateDescriptorSetWithTemplate(
   VkDevice device_handle, VkDescriptorSet descriptor_set_handle,
   VkDescriptorUpdateTemplate descriptor_update_template_handle,
   const void *data)
{
   VK_FROM_HANDLE(loongvk_descriptor_set, set, descriptor_set_handle);
   VK_FROM_HANDLE(vk_descriptor_update_template, update_template,
                  descriptor_update_template_handle);
   assert(update_template->type ==
          VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET);
   loongvk_descriptor_set_update_template(set, update_template, data);
}

static bool
loongvk_push_descriptor_layout_compatible(
   const struct loongvk_descriptor_set_layout *a,
   const struct loongvk_descriptor_set_layout *b)
{
   return a == b || !memcmp(a->vk.blake3, b->vk.blake3, sizeof(a->vk.blake3));
}

static VkResult
loongvk_push_descriptor_set_create(
   struct loongvk_cmd_buffer *cmd,
   struct loongvk_descriptor_set_layout *layout,
   const struct loongvk_descriptor_set *previous,
   struct loongvk_descriptor_set **set_out)
{
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   size_t size = sizeof(struct loongvk_descriptor_set);
   if (layout->descriptor_count >
       (SIZE_MAX - size) / sizeof(struct loongvk_descriptor))
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size += layout->descriptor_count * sizeof(struct loongvk_descriptor);
   if (layout->inline_uniform_size > SIZE_MAX - size)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   size += layout->inline_uniform_size;

   struct loongvk_descriptor_set *set =
      vk_object_zalloc(&device->vk, NULL, size, VK_OBJECT_TYPE_DESCRIPTOR_SET);
   if (!set)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   set->layout = container_of(vk_descriptor_set_layout_ref(&layout->vk),
                              struct loongvk_descriptor_set_layout, vk);
   simple_mtx_init(&set->update_mutex, mtx_plain);

   if (previous && !previous->pool &&
       loongvk_push_descriptor_layout_compatible(previous->layout, layout)) {
      memcpy(set->descriptors, previous->descriptors,
             layout->descriptor_count * sizeof(set->descriptors[0]));
      memcpy(loongvk_descriptor_set_inline_uniform_data(set),
             loongvk_descriptor_set_inline_uniform_data_const(previous),
             layout->inline_uniform_size);
   } else {
      for (uint32_t b = 0; b < layout->binding_count; b++) {
         const struct loongvk_descriptor_set_binding_layout *bind =
            &layout->binding[b];
         for (uint32_t i = 0; i < bind->array_size; i++) {
            for (uint32_t plane = 0; plane < bind->descriptor_stride; plane++) {
               struct loongvk_descriptor *descriptor =
                  &set->descriptors[bind->descriptor_index +
                                    i * bind->descriptor_stride + plane];
               descriptor->type = bind->type;
               descriptor->image.plane = plane;
               if (bind->immutable_samplers) {
                  descriptor->image.sampler = bind->immutable_samplers[i];
                  descriptor->image.sampler_valid = true;
               }
            }
         }
      }
   }

   list_addtail(&set->link, &cmd->push_descriptor_sets);
   *set_out = set;
   return VK_SUCCESS;
}

void
loongvk_cmd_buffer_free_push_descriptors(struct loongvk_cmd_buffer *cmd)
{
   struct loongvk_device *device = container_of(
      cmd->vk.base.device, struct loongvk_device, vk);
   list_for_each_entry_safe(struct loongvk_descriptor_set, set,
                            &cmd->push_descriptor_sets, link) {
      assert(!set->pool);
      list_del(&set->link);
      simple_mtx_destroy(&set->update_mutex);
      vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
      vk_object_free(&device->vk, NULL, set);
   }
}

static struct loongvk_descriptor_set_layout *
loongvk_push_descriptor_layout(struct loongvk_cmd_buffer *cmd,
                               VkPipelineLayout layout_handle, uint32_t set)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, layout_handle);
   if (!pipeline_layout || set >= pipeline_layout->set_count ||
       set >= LOONGVK_MAX_DESCRIPTOR_SETS ||
       !pipeline_layout->set_layouts[set]) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return NULL;
   }

   struct loongvk_descriptor_set_layout *layout = container_of(
      pipeline_layout->set_layouts[set],
      struct loongvk_descriptor_set_layout, vk);
   if (!(layout->vk.flags &
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return NULL;
   }
   return layout;
}

static struct loongvk_descriptor_set *
loongvk_cmd_push_descriptor_set(struct loongvk_cmd_buffer *cmd,
                                VkPipelineLayout layout_handle, uint32_t set)
{
   struct loongvk_descriptor_set_layout *layout =
      loongvk_push_descriptor_layout(cmd, layout_handle, set);
   if (!layout)
      return NULL;

   struct loongvk_descriptor_set *snapshot;
   VkResult result = loongvk_push_descriptor_set_create(
      cmd, layout, cmd->state.descriptors.sets[set], &snapshot);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return NULL;
   }

   cmd->state.descriptors.sets[set] = snapshot;
   cmd->state.descriptors.dynamic_offset_count[set] = 0;
   memset(cmd->state.descriptors.dynamic_offsets[set], 0,
          sizeof(cmd->state.descriptors.dynamic_offsets[set]));
   return snapshot;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
    /*
     * Accept any bind point whose stage flags are meaningful to this driver.
     * Compute sets VK_SHADER_STAGE_COMPUTE_BIT rather than an ALL_GRAPHICS bit,
     * so requiring a graphics bit here would reject every compute push-
     * descriptor update at record time.  The descriptor path itself is
     * stage-agnostic (it snapshots into the same set), so the bind point is
     * what matters. */
   if (!pPushDescriptorSetInfo ||
       !(pPushDescriptorSetInfo->stageFlags &
         (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT))) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   struct loongvk_descriptor_set *set = loongvk_cmd_push_descriptor_set(
      cmd, pPushDescriptorSetInfo->layout, pPushDescriptorSetInfo->set);
   if (!set)
      return;
   for (uint32_t i = 0;
        i < pPushDescriptorSetInfo->descriptorWriteCount; i++)
      loongvk_descriptor_set_write(
         set, &pPushDescriptorSetInfo->pDescriptorWrites[i]);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR
      *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(loongvk_cmd_buffer, cmd, commandBuffer);
   if (!pPushDescriptorSetWithTemplateInfo)
      return;
   VK_FROM_HANDLE(vk_descriptor_update_template, update_template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   /* A push-descriptor template is bind-point agnostic: a compute template can
    * be updated through this entry point, so only the graphics and compute bind
    * points are accepted (the driver has no ray-tracing queue). */
   if (!update_template ||
       update_template->type !=
          VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS_KHR ||
       (update_template->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS &&
        update_template->bind_point != VK_PIPELINE_BIND_POINT_COMPUTE)) {
      (LOONGVK_UNSUPPORTED_MARK(), vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT));
      return;
   }

   struct loongvk_descriptor_set *set = loongvk_cmd_push_descriptor_set(
      cmd, pPushDescriptorSetWithTemplateInfo->layout,
      pPushDescriptorSetWithTemplateInfo->set);
   if (set)
      loongvk_descriptor_set_update_template(
         set, update_template, pPushDescriptorSetWithTemplateInfo->pData);
}
