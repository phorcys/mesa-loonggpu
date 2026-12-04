/* Copyright © 2025 Red Hat
 * SPDX-License-Identifier: MIT
 */
#ifndef NIR_LOWER_CMAT_ALU_H
#define NIR_LOWER_CMAT_ALU_H

#include "nir_builder.h"

/* A componentwise operation uses each backend's existing per-invocation
 * representation. The matrix load/store callbacks own the element type
 * and vector width. They may differ between the source and destination. */
static inline bool
nir_lower_cmat_alu(nir_builder *b, nir_intrinsic_instr *intr,
                   nir_def *(*load)(nir_builder *, nir_src),
                   void (*store)(nir_builder *, nir_src, nir_def *))
{
   const nir_fp_math_control saved = b->fp_math_ctrl;
   b->fp_math_ctrl = nir_intrinsic_fp_math_ctrl(intr);
   const nir_op op = nir_intrinsic_alu_op(intr);
   nir_def *a = load(b, intr->src[1]);
   nir_def *result;
   switch (intr->intrinsic) {
   case nir_intrinsic_cmat_unary_op:
      result = nir_build_alu1(b, op, a);
      break;
   case nir_intrinsic_cmat_binary_op:
      result = nir_build_alu2(b, op, a, load(b, intr->src[2]));
      break;
   case nir_intrinsic_cmat_scalar_op:
      result = nir_build_alu2(b, op, a, intr->src[2].ssa);
      break;
   default:
      UNREACHABLE("expected componentwise cooperative matrix arithmetic");
   }
   store(b, intr->src[0], result);
   nir_instr_remove(&intr->instr);
   b->fp_math_ctrl = saved;
   return true;
}

#endif
