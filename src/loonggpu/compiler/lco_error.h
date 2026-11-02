/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_ERROR_H
#define LCO_ERROR_H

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
   /* The opt-in optimization fixpoint did not reach a stable program within
    * the round cap.  Distinct so the failure is diagnosable instead of looking
    * like a broken IR. */
   LCO_FAILURE_OPTIMIZE_FIXPOINT,
   LCO_FAILURE_COUNT,
};

const char *lco_failure_reason_name(enum lco_failure_reason reason);

#endif /* LCO_ERROR_H */
