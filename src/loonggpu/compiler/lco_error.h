/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ERROR_H
#define LCO_ERROR_H

enum lco_status {
   LCO_SUCCESS,
   LCO_ERROR_INVALID_ARGUMENT,
   LCO_ERROR_INVALID_IR,
   LCO_ERROR_UNSUPPORTED,
   LCO_ERROR_UNENCODABLE,
   LCO_ERROR_OUT_OF_MEMORY,
   LCO_ERROR_ATTEMPT_LIMIT,
   LCO_ERROR_CANCELLED,
};

enum lco_compile_stage {
   LCO_COMPILE_STAGE_NONE,
   LCO_COMPILE_STAGE_ISEL,
   LCO_COMPILE_STAGE_VALIDATE,
   LCO_COMPILE_STAGE_OPTIMIZE,
   LCO_COMPILE_STAGE_SCHEDULE,
   LCO_COMPILE_STAGE_RA,
   LCO_COMPILE_STAGE_LOWER,
   LCO_COMPILE_STAGE_PACK,
   LCO_COMPILE_STAGE_PREPARE_NIR,
};

/* Structured reason a pass refused a program.
 *
 * The error string is for humans; this enum is what the pipeline and the
 * driver branch on, so no caller has to match an error message. */
enum lco_failure_reason {
   LCO_FAILURE_NONE = 0,
   LCO_FAILURE_OUT_OF_MEMORY,
   LCO_FAILURE_INVALID_IR,
   LCO_FAILURE_UNSUPPORTED,
   LCO_FAILURE_UNENCODABLE,
   /* Register allocation could not satisfy a class.  The class is part of the
    * reason so a spiller can tell "the file is full" from "the IR is
    * broken". */
   LCO_FAILURE_VGPR_EXHAUSTED,
   LCO_FAILURE_SGPR_EXHAUSTED,
   LCO_FAILURE_LANE_MASK_EXHAUSTED,
   /* A caller-provided scratch spill budget was smaller than the pressure
    * recovery needed.  Distinct from VGPR_EXHAUSTED so a driver can tell a
    * budget refusal from a shader that no budget can fit. */
   LCO_FAILURE_SCRATCH_BUDGET,
   /* The compiler's LDS-backed register spill table did not fit.  Compute
    * callers may retry the shader using the private-segment carrier. */
   LCO_FAILURE_SPILL_LDS_CAPACITY,
   /* The opt-in optimization fixpoint did not reach a stable program within
    * the round cap.  Distinct so the failure is diagnosable instead of looking
    * like a broken IR. */
   LCO_FAILURE_OPTIMIZE_FIXPOINT,
   LCO_FAILURE_SHADER_CODE_SIZE,
   LCO_FAILURE_ATTEMPT_LIMIT,
   LCO_FAILURE_CANCELLED,
   LCO_FAILURE_LANE_COVERAGE_UNPROVEN,
   LCO_FAILURE_SCC_EXHAUSTED,
   LCO_FAILURE_COUNT,
};

const char *lco_failure_reason_name(enum lco_failure_reason reason);

#endif /* LCO_ERROR_H */
