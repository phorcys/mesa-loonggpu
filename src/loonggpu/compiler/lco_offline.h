/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_OFFLINE_H
#define LCO_OFFLINE_H

#include "lco_compile.h"

/* LCONIR02 stores the standalone frontend convention in each record.
 * Existing LCONIR01 captures use the original Vulkan replay defaults. */
enum lco_offline_option {
   LCO_OFFLINE_DESCRIPTOR_SLOTS = 1u << 0,
   LCO_OFFLINE_ROBUST_SSBO = 1u << 1,
   LCO_OFFLINE_LAYER_REPLAY = 1u << 2,
   LCO_OFFLINE_NATIVE_IMPLICIT = 1u << 3,
};
#define LCO_OFFLINE_OPTIONS (LCO_OFFLINE_DESCRIPTOR_SLOTS | LCO_OFFLINE_ROBUST_SSBO | LCO_OFFLINE_LAYER_REPLAY | LCO_OFFLINE_NATIVE_IMPLICIT)

static inline struct lco_compile_options
lco_offline_options(unsigned flags, bool legacy)
{
   return (struct lco_compile_options){
      .validate_ir = true,
      .native_implicit_gradients = flags & LCO_OFFLINE_NATIVE_IMPLICIT,
      .frontend.vulkan_descriptor_handles_are_indirect = true,
      .frontend.ssbo_descriptor_indices_are_slots = flags & LCO_OFFLINE_DESCRIPTOR_SLOTS,
      .frontend.ubo_descriptor_indices_are_slots = flags & LCO_OFFLINE_DESCRIPTOR_SLOTS,
      .pipeline.robust_ssbo_access = flags & LCO_OFFLINE_ROBUST_SSBO,
      .frontend.gs_layer_replay = flags & LCO_OFFLINE_LAYER_REPLAY,
      .abi.cs_implicit_arg_offset = LCO_ABI_VK_CS_IMPLICIT_ARG_OFFSET,
      .abi.cs_implicit_arg_staged = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_lds_limit = LCO_ABI_VK_CS_LDS_BYTES,
      .abi.draw_params_offset = legacy ? 0 : LCO_ABI_DRAW_PARAMS_OFFSET,
   };
}

#endif
