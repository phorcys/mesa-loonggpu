/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LOONG_PIPELINE_ABI_H
#define LOONG_PIPELINE_ABI_H

#include "compiler/shader_enums.h"
#include "lg200_cmd_pack.h"
#include "util/blend.h"

#include <stdbool.h>
#include <stdint.h>

struct loong_viewport_abi {
   float scale[3];
   float translate[3];
   uint32_t scissor_min_x;
   uint32_t scissor_max_x;
   uint32_t scissor_min_y;
   uint32_t scissor_max_y;
   float depth_min;
   float depth_max;
};

enum loong_compare_func {
   LOONG_COMPARE_NEVER,
   LOONG_COMPARE_LESS,
   LOONG_COMPARE_EQUAL,
   LOONG_COMPARE_LEQUAL,
   LOONG_COMPARE_GREATER,
   LOONG_COMPARE_NOTEQUAL,
   LOONG_COMPARE_GEQUAL,
   LOONG_COMPARE_ALWAYS,
};

enum loong_stencil_op {
   LOONG_STENCIL_KEEP,
   LOONG_STENCIL_ZERO,
   LOONG_STENCIL_REPLACE,
   LOONG_STENCIL_INCREMENT_CLAMP,
   LOONG_STENCIL_DECREMENT_CLAMP,
   LOONG_STENCIL_INCREMENT_WRAP,
   LOONG_STENCIL_DECREMENT_WRAP,
   LOONG_STENCIL_INVERT,
};

struct loong_stencil_face_abi {
   bool enable;
   enum loong_compare_func function;
   enum loong_stencil_op fail_op;
   enum loong_stencil_op depth_pass_op;
   enum loong_stencil_op depth_fail_op;
   uint8_t value_mask;
   uint8_t write_mask;
   uint8_t reference;
};

struct loong_depth_stencil_abi {
   float offset_units;
   float offset_factor;
   float offset_clamp;
   bool depth_enable;
   bool depth_write;
   bool depth_clamp_near;
   bool depth_clamp_far;
   enum loong_compare_func depth_function;
   struct loong_stencil_face_abi front;
   struct loong_stencil_face_abi back;
};

struct loong_depth_stencil_hw_state {
   struct LG200_DEPTH_CONTROL depth;
   struct LG200_STENCIL_FACE_CONTROL front;
   struct LG200_STENCIL_FACE_CONTROL back;
};

#define LOONG_MAX_RENDER_TARGETS 8

struct loong_blend_rt_abi {
   bool blend_enable;
   /* Route this target through a source-only blend during a logic-op draw. */
   bool logic_operation_bypass;
   enum pipe_blend_func rgb_function;
   enum pipe_blendfactor rgb_source_factor;
   enum pipe_blendfactor rgb_destination_factor;
   enum pipe_blend_func alpha_function;
   enum pipe_blendfactor alpha_source_factor;
   enum pipe_blendfactor alpha_destination_factor;
   uint8_t color_mask;
};

struct loong_blend_abi {
   unsigned rt_count;
   bool independent_enable;
   bool dual_source;
   bool logic_operation_enable;
   enum pipe_logicop logic_operation;
   float constants[4];
   struct loong_blend_rt_abi rt[LOONG_MAX_RENDER_TARGETS];
};

struct loong_blend_hw_state {
   struct LG200_BLEND_CONTROL control;
   struct LG200_BLEND_CONSTANTS constants;
   struct LG200_BLEND_RT rt[LOONG_MAX_RENDER_TARGETS];
};

/* Builds one LG200 viewport record.  `guardband` is optional: the guardband
 * is a single draw-level record, so a multi-viewport draw fills it once (from
 * the first slot) and passes NULL for the remaining viewport records. */
bool loong_pipeline_abi_build_viewport(
   const struct loong_viewport_abi *abi, struct LG200_VIEWPORT *viewport,
   struct LG200_GUARDBAND *guardband);

bool loong_pipeline_abi_build_depth_stencil(
   const struct loong_depth_stencil_abi *abi,
   struct loong_depth_stencil_hw_state *hardware);

bool loong_pipeline_abi_build_blend(
   const struct loong_blend_abi *abi,
   struct loong_blend_hw_state *hardware);

bool loong_pipeline_abi_primitive_type(
   enum mesa_prim primitive, enum LG200_PRIMITIVE_TYPE *hardware);

#endif
