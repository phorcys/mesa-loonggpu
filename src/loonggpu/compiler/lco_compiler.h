/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef LCO_COMPILER_H
#define LCO_COMPILER_H

#include "lco_compile.h"
#include "lco_ir.h"

/* Optional recovery controls used by compiler tests. Driver requests leave
 * the opaque test_options pointer in lco_compile_options null. */
struct lco_test_options {
   bool disable_optimize;
   bool disable_scratch_retry;
   bool disable_pre_scratch_spill;
   bool disable_pressure_remat_retry;
};

/* Internal entry point for pass and IR tests. Driver code uses lco_compile.h.
 *
 * The program struct survives the call, but not necessarily its storage: the
 * register-allocation retry (LCO_RA_IR_SPILL) recovers from exhaustion by
 * allocating a spilled clone, and on success replaces the program's contents
 * with it.  A caller must not hold a block or instruction pointer across this
 * call (a program that allocates without spilling keeps its original objects;
 * re-fetch from program->blocks instead of relying on that). */
enum lco_status lco_compile_program(struct lco_program *program,
                                    const struct lco_compile_options *options,
                                    struct lco_binary *out);

/* Preserve a producer's structured reason across the coarse API status. */
enum lco_status lco_pass_failure(struct lco_program *program,
                                 enum lco_failure_reason fallback,
                                 enum lco_status status);
enum lco_status lco_fail(struct lco_binary *out, enum lco_status status,
                         enum lco_compile_stage stage, const char *message);

/* Owned by the outer NIR or machine request and shared by its retries. */

enum lco_status lco_check_work(struct lco_work_budget *work, bool attempt);
bool lco_program_start_attempt(struct lco_program *program, char *error, size_t error_size);

enum lco_status lco_compile_program_with_budget(struct lco_program *program,
                                             const struct lco_compile_options *options,
                                             struct lco_work_budget *work,
                                             struct lco_binary *out);

/* Pack every instruction of \p program into the already-allocated out->code
 * (out->instruction_count must be the block total).  Shared by the shader
 * pipeline and the streamout kernel so both get one pack loop and one failure
 * path.  Returns false with \p error set when an instruction cannot be
 * encoded. */
bool lco_pack_program(const struct lco_program *program,
                      struct lco_binary *out, bool dump_ir, char *error,
                      size_t error_size);

/* Pipeline introspection and single-pass execution, for tests and tools.
 *
 * lco_pipeline_run_pass runs one named pass through the same runner the full
 * pipeline uses, so a test gets the pass's real contract validation, its
 * timing/dump hooks and its structured failure record without depending on
 * the order of its neighbours.  The name list pins the pipeline order.
 *
 * Failure contract: a pass may rewrite part of the program before it reports
 * failure.  The program remains finishable, but callers must not use
 * it for codegen or run a second pass on it; clone the program first when the
 * failure needs to be inspected (this is why the task API takes ownership). */
size_t lco_pipeline_pass_count(void);
const char *lco_pipeline_pass_name(size_t index);
enum lco_status lco_pipeline_run_pass(struct lco_program *program,
                                      const struct lco_compile_options *options,
                                      const char *name, char *error,
                                      size_t error_size);

#endif
