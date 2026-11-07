/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_error.h"

const char *
lco_failure_reason_name(enum lco_failure_reason reason)
{
   switch (reason) {
   case LCO_FAILURE_NONE: return "none";
   case LCO_FAILURE_OUT_OF_MEMORY: return "out-of-memory";
   case LCO_FAILURE_INVALID_IR: return "invalid-ir";
   case LCO_FAILURE_UNSUPPORTED: return "unsupported";
   case LCO_FAILURE_UNENCODABLE: return "unencodable";
   case LCO_FAILURE_VGPR_EXHAUSTED: return "vgpr-exhausted";
   case LCO_FAILURE_SGPR_EXHAUSTED: return "sgpr-exhausted";
   case LCO_FAILURE_SCC_EXHAUSTED: return "scc-exhausted";
   case LCO_FAILURE_LANE_MASK_EXHAUSTED: return "lane-mask-exhausted";
   case LCO_FAILURE_SCRATCH_BUDGET: return "scratch-budget-exhausted";
   case LCO_FAILURE_SPILL_LDS_CAPACITY: return "spill-lds-capacity";
   case LCO_FAILURE_OPTIMIZE_FIXPOINT: return "optimize-fixpoint";
   case LCO_FAILURE_SHADER_CODE_SIZE: return "shader-code-size";
   case LCO_FAILURE_ATTEMPT_LIMIT: return "attempt-limit";
   case LCO_FAILURE_CANCELLED: return "cancelled";
   case LCO_FAILURE_LANE_COVERAGE_UNPROVEN: return "lane-coverage-unproven";
   case LCO_FAILURE_COUNT: break;
   }
   return "unknown";
}
