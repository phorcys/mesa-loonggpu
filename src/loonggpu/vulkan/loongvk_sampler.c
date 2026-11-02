/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loongvk_private.h"

#include "loongvk_entrypoints.h"

#include "vk_common_entrypoints.h"
#include "vk_format.h"
#include "vk_log.h"

static bool
loongvk_sampler_border_supported(const VkSamplerCreateInfo *info)
{
   const bool uses_border =
      info->addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
      info->addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
      info->addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
   /* The standard opaque border colors ride the per-device dynamic border
    * table entry (LOONG_BORDER_COLOR_POINTER, written per draw under a global
    * last-wins lock); loongvk_border_color_value supplies the four floats.
    * VK_EXT_custom_border_color is not advertised, so the custom enums are
    * rejected here. */
   return !uses_border ||
          info->borderColor == VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK ||
          info->borderColor == VK_BORDER_COLOR_INT_TRANSPARENT_BLACK ||
          info->borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK ||
          info->borderColor == VK_BORDER_COLOR_INT_OPAQUE_BLACK ||
          info->borderColor == VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE ||
          info->borderColor == VK_BORDER_COLOR_INT_OPAQUE_WHITE;
}

/* The VkSamplerCreateInfo valid-usage contract for an unnormalized sampler
 * (VUID-VkSamplerCreateInfo-unnormalizedCoordinates-01072..01077 plus the
 * VK_KHR_sampler_ycbcr_conversion 01646 restriction).  Vulkan core requires
 * unnormalized-coordinate samplers without any feature gate; LoongVK
 * supports them through the LG200 sampler-descriptor FORCE_UNNORMALIZED bit
 * (bit 15 set, image type still 2D).  Combinations that the hardware contract
 * cannot express fail closed with VK_ERROR_FEATURE_NOT_PRESENT. */
static bool
loongvk_sampler_unnormal_valid(const VkSamplerCreateInfo *info)
{
   if (!info->unnormalizedCoordinates)
      return true;

   /* Sampler-side restrictions that follow directly from the Vulkan
    * unnormalized semantics: a single mip is selected by definition, so
    * mipmap mode must not be LINEAR; no anisotropy; no depth compare; both
    * filters must agree; wrap must be clamp-to-edge/border (repeat and
    * mirror address modes are undefined for unnormalized coordinates);
    * and minLod/maxLod must be the zero default (the LG200 descriptor
    * LOD fields feed the sampler's level selection, which unnormalized
    * sampling bypasses). */
   if (info->mipmapMode != VK_SAMPLER_MIPMAP_MODE_NEAREST ||
       info->anisotropyEnable || info->compareEnable ||
       info->minFilter != info->magFilter ||
       (info->addressModeU != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
        info->addressModeU != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) ||
       (info->addressModeV != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
        info->addressModeV != VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) ||
       info->minLod != 0.0f || info->maxLod != 0.0f)
      return false;

   const struct VkSamplerYcbcrConversionInfo *yc_info =
      vk_find_struct_const(info->pNext,
                           SAMPLER_YCBCR_CONVERSION_INFO);
   if (yc_info)
      return false;

   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateSampler(VkDevice device_handle,
                      const VkSamplerCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkSampler *pSampler)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (pCreateInfo->flags ||
       (pCreateInfo->anisotropyEnable &&
        (!device->vk.enabled_features.samplerAnisotropy ||
         !isfinite(pCreateInfo->maxAnisotropy) ||
         pCreateInfo->maxAnisotropy < 1.0f)) ||
       !loongvk_sampler_border_supported(pCreateInfo) ||
       !loongvk_sampler_unnormal_valid(pCreateInfo))
      return vk_error(device, VK_ERROR_FEATURE_NOT_PRESENT);

   struct loongvk_sampler *sampler =
      vk_sampler_create(&device->vk, pCreateInfo, pAllocator,
                        sizeof(*sampler));
   if (!sampler)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   sampler->state = (struct loongvk_sampler_state) {
      .min_filter = pCreateInfo->minFilter,
      .mag_filter = pCreateInfo->magFilter,
      .mipmap_mode = pCreateInfo->mipmapMode,
      .address_mode_u = pCreateInfo->addressModeU,
      .address_mode_v = pCreateInfo->addressModeV,
      .address_mode_w = pCreateInfo->addressModeW,
      .border_color = pCreateInfo->borderColor,
      .compare_enable = pCreateInfo->compareEnable,
      .compare_op = pCreateInfo->compareOp,
      .anisotropy_enable = pCreateInfo->anisotropyEnable,
      .unnormalized_coordinates = pCreateInfo->unnormalizedCoordinates,
      .max_anisotropy = pCreateInfo->maxAnisotropy,
      .mip_lod_bias = pCreateInfo->mipLodBias,
      .min_lod = pCreateInfo->minLod,
      .max_lod = pCreateInfo->maxLod,
   };
   if (sampler->vk.ycbcr_conversion) {
      sampler->state.ycbcr_conversion =
         sampler->vk.ycbcr_conversion->state;
      sampler->state.ycbcr_plane_count =
         vk_format_get_plane_count(sampler->vk.ycbcr_conversion->state.format);
   }
   *pSampler = loongvk_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroySampler(VkDevice device_handle, VkSampler sampler_handle,
                       const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   VK_FROM_HANDLE(loongvk_sampler, sampler, sampler_handle);
   if (!sampler)
      return;
   vk_sampler_destroy(&device->vk, pAllocator, &sampler->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
loongvk_CreateSamplerYcbcrConversion(
   VkDevice device_handle,
   const VkSamplerYcbcrConversionCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkSamplerYcbcrConversion *pYcbcrConversion)
{
   VK_FROM_HANDLE(loongvk_device, device, device_handle);
   if (!loongvk_ycbcr_format_supported(pCreateInfo->format))
      return vk_error(device, VK_ERROR_FORMAT_NOT_SUPPORTED);
   return vk_common_CreateSamplerYcbcrConversion(
      device_handle, pCreateInfo, pAllocator, pYcbcrConversion);
}

VKAPI_ATTR void VKAPI_CALL
loongvk_DestroySamplerYcbcrConversion(
   VkDevice device_handle, VkSamplerYcbcrConversion ycbcrConversion,
   const VkAllocationCallbacks *pAllocator)
{
   vk_common_DestroySamplerYcbcrConversion(
      device_handle, ycbcrConversion, pAllocator);
}
