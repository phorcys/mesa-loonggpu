/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT */
#ifndef LOONGGPU_ETC_H
#define LOONGGPU_ETC_H

#include <stdint.h>
#include <stdbool.h>

#include "vulkan/vulkan_core.h"

VkFormat loonggpu_decoded_format(VkFormat format);
VkFormat loonggpu_block_variant(VkFormat format, unsigned index);

struct loonggpu_image_format_info;
bool loonggpu_decoded_format_info(VkFormat format,
                                   struct loonggpu_image_format_info *info);

static inline bool
loonggpu_format_is_block_decoded(VkFormat format)
{
   return loonggpu_decoded_format(format) != VK_FORMAT_UNDEFINED;
}

void loonggpu_decode_image_block(VkFormat format, const uint8_t *src, uint8_t *dst,
                              unsigned stride);

#endif
