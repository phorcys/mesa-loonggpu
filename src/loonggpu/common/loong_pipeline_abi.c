/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "loong_pipeline_abi.h"

#include "util/u_math.h"

#include <math.h>
#include <string.h>

static bool
loong_pipeline_abi_compare_function(enum loong_compare_func function,
                                    enum LG200_COMPARE_FUNCTION *hardware)
{
   switch (function) {
   case LOONG_COMPARE_NEVER:
      *hardware = LG200_COMPARE_FUNCTION_NEVER;
      return true;
   case LOONG_COMPARE_LESS:
      *hardware = LG200_COMPARE_FUNCTION_LESS;
      return true;
   case LOONG_COMPARE_EQUAL:
      *hardware = LG200_COMPARE_FUNCTION_EQUAL;
      return true;
   case LOONG_COMPARE_LEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_LESS_OR_EQUAL;
      return true;
   case LOONG_COMPARE_GREATER:
      *hardware = LG200_COMPARE_FUNCTION_GREATER;
      return true;
   case LOONG_COMPARE_NOTEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_NOT_EQUAL;
      return true;
   case LOONG_COMPARE_GEQUAL:
      *hardware = LG200_COMPARE_FUNCTION_GREATER_OR_EQUAL;
      return true;
   case LOONG_COMPARE_ALWAYS:
      *hardware = LG200_COMPARE_FUNCTION_ALWAYS;
      return true;
   }
   return false;
}

static bool
loong_pipeline_abi_stencil_operation(enum loong_stencil_op operation,
                                     enum LG200_STENCIL_OPERATION *hardware)
{
   switch (operation) {
   case LOONG_STENCIL_KEEP:
      *hardware = LG200_STENCIL_OPERATION_KEEP;
      return true;
   case LOONG_STENCIL_ZERO:
      *hardware = LG200_STENCIL_OPERATION_ZERO;
      return true;
   case LOONG_STENCIL_REPLACE:
      *hardware = LG200_STENCIL_OPERATION_REPLACE;
      return true;
   case LOONG_STENCIL_INCREMENT_CLAMP:
      *hardware = LG200_STENCIL_OPERATION_INCREMENT_CLAMP;
      return true;
   case LOONG_STENCIL_DECREMENT_CLAMP:
      *hardware = LG200_STENCIL_OPERATION_DECREMENT_CLAMP;
      return true;
   case LOONG_STENCIL_INCREMENT_WRAP:
      *hardware = LG200_STENCIL_OPERATION_INCREMENT_WRAP;
      return true;
   case LOONG_STENCIL_DECREMENT_WRAP:
      *hardware = LG200_STENCIL_OPERATION_DECREMENT_WRAP;
      return true;
   case LOONG_STENCIL_INVERT:
      *hardware = LG200_STENCIL_OPERATION_INVERT;
      return true;
   }
   return false;
}

static bool
loong_pipeline_abi_stencil_face(
   const struct loong_stencil_face_abi *abi,
   struct LG200_STENCIL_FACE_CONTROL *hardware)
{
   *hardware = (struct LG200_STENCIL_FACE_CONTROL){0};
   if (!abi->enable)
      return true;

   enum LG200_COMPARE_FUNCTION function;
   enum LG200_STENCIL_OPERATION fail, depth_pass, depth_fail;
   if (!loong_pipeline_abi_compare_function(abi->function, &function) ||
       !loong_pipeline_abi_stencil_operation(abi->fail_op, &fail) ||
       !loong_pipeline_abi_stencil_operation(abi->depth_pass_op,
                                             &depth_pass) ||
       !loong_pipeline_abi_stencil_operation(abi->depth_fail_op,
                                             &depth_fail))
      return false;

   *hardware = (struct LG200_STENCIL_FACE_CONTROL) {
      .enable = true,
      .function = function,
      .fail_operation = fail,
      .depth_pass_operation = depth_pass,
      .depth_fail_operation = depth_fail,
      .value_mask = abi->value_mask,
      .write_mask = abi->write_mask,
   };
   return true;
}

bool
loong_pipeline_abi_build_depth_stencil(
   const struct loong_depth_stencil_abi *abi,
   struct loong_depth_stencil_hw_state *hardware)
{
   if (!abi || !hardware || !isfinite(abi->offset_units) ||
       !isfinite(abi->offset_factor) || !isfinite(abi->offset_clamp))
      return false;

   /* The depth/stencil unit commits the whole 32-bit Z24S8 word whenever
    * the *applied* stencil operation is REPLACE.  On a path that never runs
    * the depth test the committed depth is a stale zero and the
    * destination's unmasked stencil bits are dropped, so an op field the
    * draw cannot reach must not be left holding a write:
    *
    *  - the depth-fail op is unobservable when the depth test cannot fail
    *    (test disabled, or the function is ALWAYS);
    *  - the depth-pass op is unobservable when the depth test always fails
    *    (the function is NEVER, with the test enabled);
    *  - a face whose stencil function is NEVER only ever takes its fail op,
    *    and one whose function is ALWAYS only ever takes a pass op;
    *  - when both enabled faces are NEVER no fragment can reach the depth
    *    test at all, so the depth write itself is unobservable.
    *
    * Zeroing those fields is a no-op for the GL/Vulkan semantics and it
    * stops the stale word commit. */
   struct loong_stencil_face_abi front = abi->front;
   struct loong_stencil_face_abi back = abi->back;
   /* One-sided state is signalled by the second face's enable bit alone
    * (pipe_stencil_state.enabled: "stencil[0]: stencil enabled,
    * stencil[1]: two-side enabled"), and the front state then applies to
    * BOTH faces.  The other fields of the disabled entry carry stale data,
    * so mapping the entry straight to a disabled hardware back face lets a
    * back-facing fragment pass the stencil test unconditionally. */
   if (!back.enable)
      back = front;
   const bool depth_can_fail =
      abi->depth_enable && abi->depth_function != LOONG_COMPARE_ALWAYS;
   const bool depth_can_pass =
      !abi->depth_enable || abi->depth_function != LOONG_COMPARE_NEVER;
   if (!depth_can_fail) {
      front.depth_fail_op = LOONG_STENCIL_KEEP;
      back.depth_fail_op = LOONG_STENCIL_KEEP;
   }
   if (!depth_can_pass) {
      front.depth_pass_op = LOONG_STENCIL_KEEP;
      back.depth_pass_op = LOONG_STENCIL_KEEP;
   }
   if (front.enable && front.function == LOONG_COMPARE_NEVER) {
      front.depth_pass_op = LOONG_STENCIL_KEEP;
      front.depth_fail_op = LOONG_STENCIL_KEEP;
   }
   if (back.enable && back.function == LOONG_COMPARE_NEVER) {
      back.depth_pass_op = LOONG_STENCIL_KEEP;
      back.depth_fail_op = LOONG_STENCIL_KEEP;
   }
   if (front.enable && front.function == LOONG_COMPARE_ALWAYS)
      front.fail_op = LOONG_STENCIL_KEEP;
   if (back.enable && back.function == LOONG_COMPARE_ALWAYS)
      back.fail_op = LOONG_STENCIL_KEEP;
   const bool stencil_always_fails =
      front.enable && front.function == LOONG_COMPARE_NEVER &&
      back.enable && back.function == LOONG_COMPARE_NEVER;

   enum LG200_COMPARE_FUNCTION depth_function;
   if (!loong_pipeline_abi_compare_function(abi->depth_function,
                                            &depth_function) ||
       !loong_pipeline_abi_stencil_face(&front, &hardware->front) ||
       !loong_pipeline_abi_stencil_face(&back, &hardware->back))
      return false;

   hardware->depth = (struct LG200_DEPTH_CONTROL) {
      .offset_units_bits = fui(abi->offset_units),
      .offset_factor_bits = fui(abi->offset_factor),
      .offset_clamp_bits = fui(abi->offset_clamp),
      .depth_enable = abi->depth_enable,
      .depth_write = abi->depth_enable && abi->depth_write &&
                     !stencil_always_fails,
      .depth_clamp_near = abi->depth_clamp_near,
      .depth_clamp_far = abi->depth_clamp_far,
      /* With every enabled face NEVER no fragment can reach the depth
       * test, so its function is unobservable, and neutralising it is what
       * stops the stale word commit: a draw with dfunc=ALWAYS would write
       * depth 0.0 over the whole quad while still applying the stencil
       * REPLACE. */
      .depth_function =
         stencil_always_fails ? LG200_COMPARE_FUNCTION_NEVER : depth_function,
      .front_stencil_reference = abi->front.reference,
      .back_stencil_reference = abi->back.reference,
   };
   return true;
}

static bool
loong_pipeline_abi_blend_function(enum pipe_blend_func function,
                                  enum LG200_BLEND_FUNCTION *hardware)
{
   switch (function) {
   case PIPE_BLEND_ADD:
      *hardware = LG200_BLEND_FUNCTION_ADD;
      return true;
   case PIPE_BLEND_SUBTRACT:
      *hardware = LG200_BLEND_FUNCTION_SUBTRACT;
      return true;
   case PIPE_BLEND_REVERSE_SUBTRACT:
      *hardware = LG200_BLEND_FUNCTION_REVERSE_SUBTRACT;
      return true;
   case PIPE_BLEND_MIN:
      *hardware = LG200_BLEND_FUNCTION_MINIMUM;
      return true;
   case PIPE_BLEND_MAX:
      *hardware = LG200_BLEND_FUNCTION_MAXIMUM;
      return true;
   }
   return false;
}

static bool
loong_pipeline_abi_blend_factor(enum pipe_blendfactor factor,
                                enum LG200_BLEND_FACTOR *hardware)
{
   switch (factor) {
   case PIPE_BLENDFACTOR_ONE:
      *hardware = LG200_BLEND_FACTOR_ONE;
      return true;
   case PIPE_BLENDFACTOR_SRC_COLOR:
      *hardware = LG200_BLEND_FACTOR_SOURCE_COLOR;
      return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA:
      *hardware = LG200_BLEND_FACTOR_SOURCE_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_DST_ALPHA:
      *hardware = LG200_BLEND_FACTOR_DESTINATION_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_DST_COLOR:
      *hardware = LG200_BLEND_FACTOR_DESTINATION_COLOR;
      return true;
   case PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE:
      *hardware = LG200_BLEND_FACTOR_SOURCE_ALPHA_SATURATE;
      return true;
   case PIPE_BLENDFACTOR_CONST_COLOR:
      *hardware = LG200_BLEND_FACTOR_CONSTANT_COLOR;
      return true;
   case PIPE_BLENDFACTOR_CONST_ALPHA:
      *hardware = LG200_BLEND_FACTOR_CONSTANT_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_SRC1_COLOR:
      *hardware = LG200_BLEND_FACTOR_SOURCE_1_COLOR;
      return true;
   case PIPE_BLENDFACTOR_SRC1_ALPHA:
      *hardware = LG200_BLEND_FACTOR_SOURCE_1_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_ZERO:
      *hardware = LG200_BLEND_FACTOR_ZERO;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC_COLOR:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC_ALPHA:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_INV_DST_ALPHA:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_DESTINATION_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_INV_DST_COLOR:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_DESTINATION_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_CONST_COLOR:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_CONST_ALPHA:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC1_COLOR:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_1_COLOR;
      return true;
   case PIPE_BLENDFACTOR_INV_SRC1_ALPHA:
      *hardware = LG200_BLEND_FACTOR_ONE_MINUS_SOURCE_1_ALPHA;
      return true;
   }
   return false;
}

static bool
loong_pipeline_abi_logic_operation(enum pipe_logicop operation,
                                   enum LG200_LOGIC_OPERATION *hardware)
{
   switch (operation) {
   case PIPE_LOGICOP_CLEAR:
      *hardware = LG200_LOGIC_OPERATION_CLEAR;
      return true;
   case PIPE_LOGICOP_NOR:
      *hardware = LG200_LOGIC_OPERATION_NOR;
      return true;
   case PIPE_LOGICOP_AND_INVERTED:
      *hardware = LG200_LOGIC_OPERATION_AND_INVERTED;
      return true;
   case PIPE_LOGICOP_COPY_INVERTED:
      *hardware = LG200_LOGIC_OPERATION_COPY_INVERTED;
      return true;
   case PIPE_LOGICOP_AND_REVERSE:
      *hardware = LG200_LOGIC_OPERATION_AND_REVERSE;
      return true;
   case PIPE_LOGICOP_INVERT:
      *hardware = LG200_LOGIC_OPERATION_INVERT;
      return true;
   case PIPE_LOGICOP_XOR:
      *hardware = LG200_LOGIC_OPERATION_XOR;
      return true;
   case PIPE_LOGICOP_NAND:
      *hardware = LG200_LOGIC_OPERATION_NAND;
      return true;
   case PIPE_LOGICOP_AND:
      *hardware = LG200_LOGIC_OPERATION_AND;
      return true;
   case PIPE_LOGICOP_EQUIV:
      *hardware = LG200_LOGIC_OPERATION_EQUIVALENT;
      return true;
   case PIPE_LOGICOP_NOOP:
      *hardware = LG200_LOGIC_OPERATION_NOOP;
      return true;
   case PIPE_LOGICOP_OR_INVERTED:
      *hardware = LG200_LOGIC_OPERATION_OR_INVERTED;
      return true;
   case PIPE_LOGICOP_COPY:
      *hardware = LG200_LOGIC_OPERATION_COPY;
      return true;
   case PIPE_LOGICOP_OR_REVERSE:
      *hardware = LG200_LOGIC_OPERATION_OR_REVERSE;
      return true;
   case PIPE_LOGICOP_OR:
      *hardware = LG200_LOGIC_OPERATION_OR;
      return true;
   case PIPE_LOGICOP_SET:
      *hardware = LG200_LOGIC_OPERATION_SET;
      return true;
   }
   return false;
}

static bool
loong_pipeline_abi_dual_source_factor(enum pipe_blendfactor factor)
{
   return factor == PIPE_BLENDFACTOR_SRC1_COLOR ||
          factor == PIPE_BLENDFACTOR_SRC1_ALPHA ||
          factor == PIPE_BLENDFACTOR_INV_SRC1_COLOR ||
          factor == PIPE_BLENDFACTOR_INV_SRC1_ALPHA;
}

bool
loong_pipeline_abi_build_blend(const struct loong_blend_abi *abi,
                               struct loong_blend_hw_state *hardware)
{
   /* The LG200 dual-source carrier has two SIO1 export slots but only one
    * physical render target, so a dual-source draw may cover a single target
    * only.  Any other combination is refused. */
   if (!abi || !hardware || abi->rt_count > LOONG_MAX_RENDER_TARGETS ||
       (abi->dual_source && abi->rt_count > 1))
      return false;

   memset(hardware, 0, sizeof(*hardware));
   enum LG200_LOGIC_OPERATION logic_operation = 0;
   if (abi->logic_operation_enable &&
       !loong_pipeline_abi_logic_operation(abi->logic_operation,
                                           &logic_operation))
      return false;

   hardware->control = (struct LG200_BLEND_CONTROL) {
      .independent_enable = abi->independent_enable,
      .dual_source = abi->dual_source,
      .logic_operation_enable = abi->logic_operation_enable,
      .logic_operation = logic_operation,
   };
   hardware->constants = (struct LG200_BLEND_CONSTANTS) {
      .red_bits = fui(abi->constants[0]),
      .green_bits = fui(abi->constants[1]),
      .blue_bits = fui(abi->constants[2]),
      .alpha_bits = fui(abi->constants[3]),
   };

   for (unsigned i = 0; i < abi->rt_count; i++) {
      const struct loong_blend_rt_abi *rt = &abi->rt[i];
      struct LG200_BLEND_RT *hw = &hardware->rt[i];
      if (rt->color_mask & ~0xf)
         return false;
      hw->color_mask = rt->color_mask;
      if (abi->logic_operation_enable && rt->logic_operation_bypass) {
         /* Subtract the hardware zero term to preserve a negative zero source. */
         hw->blend_enable = true;
         hw->rgb_function = LG200_BLEND_FUNCTION_SUBTRACT;
         hw->rgb_source_factor = LG200_BLEND_FACTOR_ONE;
         hw->rgb_destination_factor = LG200_BLEND_FACTOR_ZERO;
         hw->alpha_function = LG200_BLEND_FUNCTION_SUBTRACT;
         hw->alpha_source_factor = LG200_BLEND_FACTOR_ONE;
         hw->alpha_destination_factor = LG200_BLEND_FACTOR_ZERO;
         continue;
      }
      if (!rt->blend_enable || abi->logic_operation_enable)
         continue;

      if ((!abi->dual_source &&
           (loong_pipeline_abi_dual_source_factor(rt->rgb_source_factor) ||
            loong_pipeline_abi_dual_source_factor(
               rt->rgb_destination_factor) ||
            loong_pipeline_abi_dual_source_factor(rt->alpha_source_factor) ||
            loong_pipeline_abi_dual_source_factor(
               rt->alpha_destination_factor))) ||
          !loong_pipeline_abi_blend_function(rt->rgb_function,
                                             &hw->rgb_function) ||
          !loong_pipeline_abi_blend_factor(rt->rgb_source_factor,
                                           &hw->rgb_source_factor) ||
          !loong_pipeline_abi_blend_factor(rt->rgb_destination_factor,
                                           &hw->rgb_destination_factor) ||
          !loong_pipeline_abi_blend_function(rt->alpha_function,
                                             &hw->alpha_function) ||
          !loong_pipeline_abi_blend_factor(rt->alpha_source_factor,
                                           &hw->alpha_source_factor) ||
          !loong_pipeline_abi_blend_factor(rt->alpha_destination_factor,
                                           &hw->alpha_destination_factor))
         return false;
      hw->blend_enable = true;
   }
   return true;
}

bool
loong_pipeline_abi_primitive_type(enum mesa_prim primitive,
                                  enum LG200_PRIMITIVE_TYPE *hardware)
{
   if (!hardware)
      return false;

   switch (primitive) {
   case MESA_PRIM_POINTS:
      *hardware = LG200_PRIMITIVE_TYPE_POINT_LIST;
      return true;
   case MESA_PRIM_LINES:
      *hardware = LG200_PRIMITIVE_TYPE_LINE_LIST;
      return true;
   case MESA_PRIM_LINE_LOOP:
      *hardware = LG200_PRIMITIVE_TYPE_LINE_LOOP;
      return true;
   case MESA_PRIM_LINE_STRIP:
      *hardware = LG200_PRIMITIVE_TYPE_LINE_STRIP;
      return true;
   case MESA_PRIM_TRIANGLES:
      *hardware = LG200_PRIMITIVE_TYPE_TRIANGLE_LIST;
      return true;
   case MESA_PRIM_TRIANGLE_STRIP:
      *hardware = LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP;
      return true;
   case MESA_PRIM_TRIANGLE_FAN:
      *hardware = LG200_PRIMITIVE_TYPE_TRIANGLE_FAN;
      return true;
   case MESA_PRIM_QUADS:
      *hardware = LG200_PRIMITIVE_TYPE_QUAD_LIST;
      return true;
   case MESA_PRIM_QUAD_STRIP:
      *hardware = LG200_PRIMITIVE_TYPE_QUAD_STRIP;
      return true;
   case MESA_PRIM_POLYGON:
      *hardware = LG200_PRIMITIVE_TYPE_POLYGON;
      return true;
   case MESA_PRIM_LINES_ADJACENCY:
      *hardware = LG200_PRIMITIVE_TYPE_LINE_LIST_ADJACENCY;
      return true;
   case MESA_PRIM_LINE_STRIP_ADJACENCY:
      *hardware = LG200_PRIMITIVE_TYPE_LINE_STRIP_ADJACENCY;
      return true;
   case MESA_PRIM_TRIANGLES_ADJACENCY:
      *hardware = LG200_PRIMITIVE_TYPE_TRIANGLE_LIST_ADJACENCY;
      return true;
   case MESA_PRIM_TRIANGLE_STRIP_ADJACENCY:
      *hardware = LG200_PRIMITIVE_TYPE_TRIANGLE_STRIP_ADJACENCY;
      return true;
   default:
      return false;
   }
}

static float
loong_guardband_extent(float scale, float translate)
{
   const float magnitude = fabsf(scale);

   if (magnitude == 0.0f)
      return 0.0f;
   return MAX2((16383.0f - fabsf(translate)) / magnitude, 0.0f);
}

bool
loong_pipeline_abi_build_viewport(const struct loong_viewport_abi *abi,
                                  struct LG200_VIEWPORT *viewport,
                                  struct LG200_GUARDBAND *guardband)
{
   /* The guardband is a single draw-level record (one LOONG_STATE_GUARDBAND
    * slot), so a multi-viewport draw fills it once, from the first slot, and
    * passes NULL for the remaining viewport records. */
   /* V10-22 inverted-range experiment: u-l-i-g documents the Z pair as scale
    * (half the range) plus offset (midpoint or near value) and does NOT state a
    * depth_min <= depth_max requirement; whether the rasterizer clamps to the
    * two bounds is UNRESOLVED there.  The rejection below is therefore our own
    * gate, so LOONGVK_ALLOW_INVERTED_DEPTH_RANGE=1 lets an inverted range
    * through unchanged for a single-case experiment.  The submit path still
    * sorts depth_min/depth_max by default, i.e. this arm only matters together
    * with LOONGVK_DEPTH_RANGE_UNSORTED=1.
    *
    * Result of that experiment (2026-11-08): passing the inverted endpoints
    * through made cases that pass with the sorted form fail, i.e. the inverted
    * range is NOT expressible in this record contract.  The gate is therefore
    * REQUIRED, not a workaround to delete, and inverted depth ranges stay
    * UNRESOLVED (u-l-i-g leaves the clamp-vs-compare semantics UNRESOLVED too).
    * Both env arms are triage-only and must never become defaults. */
   const bool allow_inverted =
      getenv("LOONGVK_ALLOW_INVERTED_DEPTH_RANGE") != NULL;
   if (!abi || !viewport ||
       abi->scissor_min_x > abi->scissor_max_x ||
       abi->scissor_min_y > abi->scissor_max_y ||
       (!allow_inverted && abi->depth_min > abi->depth_max))
      return false;

   for (unsigned i = 0; i < 3; i++) {
      if (!isfinite(abi->scale[i]) || !isfinite(abi->translate[i]))
         return false;
   }
   if (!isfinite(abi->depth_min) || !isfinite(abi->depth_max))
      return false;

   *viewport = (struct LG200_VIEWPORT) {
      .x_scale_bits = fui(abi->scale[0]),
      .x_offset_bits = fui(abi->translate[0]),
      .y_scale_bits = fui(abi->scale[1]),
      .y_offset_bits = fui(abi->translate[1]),
      .z_scale_bits = fui(abi->scale[2]),
      .z_offset_bits = fui(abi->translate[2]),
      .scissor_min_x = abi->scissor_min_x,
      .scissor_max_x = abi->scissor_max_x,
      .scissor_min_y = abi->scissor_min_y,
      .scissor_max_y = abi->scissor_max_y,
      .depth_min_bits = fui(abi->depth_min),
      .depth_max_bits = fui(abi->depth_max),
   };
   if (guardband) {
      const float x =
         loong_guardband_extent(abi->scale[0], abi->translate[0]);
      const float y =
         loong_guardband_extent(abi->scale[1], abi->translate[1]);
      *guardband = (struct LG200_GUARDBAND) {
         .min_x_bits = fui(x),
         .max_x_bits = fui(x),
         .min_y_bits = fui(y),
         .max_y_bits = fui(y),
      };
   }
   return true;
}
