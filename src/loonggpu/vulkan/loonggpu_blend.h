/* SPDX-License-Identifier: MIT */
#ifndef LOONGGPU_BLEND_H
#define LOONGGPU_BLEND_H

#include "loong_pipeline_abi.h"
#include "vk_blend.h"

static inline struct loong_blend_rt_abi
loonggpu_blend_equation(VkColorBlendEquationEXT eq)
{
   /* LG200 applies factors before MIN/MAX compares the components. */
   const bool rgb_minmax = eq.colorBlendOp == VK_BLEND_OP_MIN || eq.colorBlendOp == VK_BLEND_OP_MAX;
   const bool alpha_minmax = eq.alphaBlendOp == VK_BLEND_OP_MIN || eq.alphaBlendOp == VK_BLEND_OP_MAX;
   return (struct loong_blend_rt_abi) {
      .rgb_function = vk_blend_op_to_pipe(eq.colorBlendOp),
      .rgb_source_factor = rgb_minmax ? PIPE_BLENDFACTOR_ONE : vk_blend_factor_to_pipe(eq.srcColorBlendFactor),
      .rgb_destination_factor = rgb_minmax ? PIPE_BLENDFACTOR_ONE : vk_blend_factor_to_pipe(eq.dstColorBlendFactor),
      .alpha_function = vk_blend_op_to_pipe(eq.alphaBlendOp),
      .alpha_source_factor = alpha_minmax ? PIPE_BLENDFACTOR_ONE : vk_blend_factor_to_pipe(eq.srcAlphaBlendFactor),
      .alpha_destination_factor = alpha_minmax ? PIPE_BLENDFACTOR_ONE : vk_blend_factor_to_pipe(eq.dstAlphaBlendFactor),
   };
}

/* The A2 epilogue can evaluate factors that depend on the primary alpha
 * and blend constant. RGB may still use the original primary alpha, which
 * the epilogue replicates in the secondary RGB output. */
static inline bool
loonggpu_can_round_blend_alpha(const struct loong_blend_rt_abi *rt)
{
   if (rt->alpha_function != PIPE_BLEND_ADD && rt->alpha_function != PIPE_BLEND_SUBTRACT)
      return false;
   const enum pipe_blendfactor rgb[] = {
      rt->rgb_source_factor, rt->rgb_destination_factor,
   };
   const enum pipe_blendfactor alpha[] = {
      rt->alpha_source_factor, rt->alpha_destination_factor,
   };
   for (unsigned i = 0; i < 2; i++) {
      enum pipe_blendfactor f = util_blendfactor_without_invert(rgb[i]);
      if (f == PIPE_BLENDFACTOR_SRC1_COLOR || f == PIPE_BLENDFACTOR_SRC1_ALPHA ||
          f == PIPE_BLENDFACTOR_SRC_ALPHA_SATURATE)
         return false;
      f = util_blendfactor_without_invert(util_blendfactor_to_alpha(alpha[i]));
      if (f != PIPE_BLENDFACTOR_ONE && f != PIPE_BLENDFACTOR_SRC_ALPHA &&
          f != PIPE_BLENDFACTOR_CONST_ALPHA)
         return false;
   }
   return true;
}

#endif
