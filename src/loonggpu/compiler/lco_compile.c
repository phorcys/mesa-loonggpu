/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_compiler.h"
#include "lco_branch.h"
#include "lco_alloc.h"
#include "lco_dag.h"
#include "lco_debug.h"
#include "lco_disasm.h"
#include "lco_flags.h"
#include "lco_exec_verify.h"
#include "lco_liveness.h"
#include "lco_pack.h"
#include "lco_pack_internal.h"
#include "lco_passes.h"
#include "lco_post_ra.h"
#include "lco_ra_internal.h"
#include "lco_ra_place.h"
#include "lco_ra_verify.h"
#include "lco_schedule_post_ra.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include "util/macros.h"
#include "util/os_time.h"

#include <string.h>
#include <time.h>

/* Compose a driver-facing message from the diagnostic text and the structured
 * reason.  The text is prose; the reason is the contract, so a log line that
 * carries both lets a bug report be classified without parsing the wording. */
void
lco_binary_error_with_reason(const struct lco_binary *binary, char *buf,
                             size_t size)
{
   if (!buf || !size)
      return;
   const char *name =
      binary ? lco_failure_reason_name(binary->failure) : "unknown";
   if (binary && binary->error[0])
      snprintf(buf, size, "%s (reason: %s)", binary->error, name);
   else
      snprintf(buf, size, "reason: %s", name);
}

/* Map a coarse pipeline status onto the structured failure reason used when a
 * pass did not record a more specific one. */
enum lco_failure_reason
lco_failure_reason_for_status(enum lco_status status)
{
   switch (status) {
   case LCO_SUCCESS:
      return LCO_FAILURE_NONE;
   case LCO_ERROR_INVALID_ARGUMENT:
   case LCO_ERROR_INVALID_IR:
      return LCO_FAILURE_INVALID_IR;
   case LCO_ERROR_UNSUPPORTED:
      return LCO_FAILURE_UNSUPPORTED;
   case LCO_ERROR_UNENCODABLE:
      return LCO_FAILURE_UNENCODABLE;
   case LCO_ERROR_OUT_OF_MEMORY:
      return LCO_FAILURE_OUT_OF_MEMORY;
   case LCO_ERROR_CANCELLED:
      return LCO_FAILURE_CANCELLED;
   case LCO_ERROR_ATTEMPT_LIMIT:
      return LCO_FAILURE_ATTEMPT_LIMIT;
   }
   return LCO_FAILURE_INVALID_IR;
}

enum lco_status
lco_check_work(struct lco_work_budget *work, bool attempt)
{
   if (!work || work->status != LCO_SUCCESS)
      return work ? work->status : LCO_SUCCESS;
   const struct lco_compile_options *options = work->options;
   if (options && options->is_cancelled && options->is_cancelled(options->cancel_data))
      return work->status = LCO_ERROR_CANCELLED;
   if (attempt) {
      /* Allow recovery across several NIR variants and allocation engines
       * while bounding their combined cost under the normal policy. */
      const unsigned limit = options && options->attempt_limit ? options->attempt_limit : 64;
      if (work->used >= limit)
         return work->status = LCO_ERROR_ATTEMPT_LIMIT;
      ++work->used;
      if (options && options->stats)
         options->stats->work_units = work->used;
   }
   return LCO_SUCCESS;
}

bool
lco_program_start_attempt(struct lco_program *program, char *error, size_t error_size)
{
   const enum lco_status status = lco_check_work(program->work, true);
   if (status == LCO_SUCCESS)
      return true;
   program->failure = lco_failure_reason_for_status(status);
   program->ra.demand = (struct lco_ra_demand){0};
   if (error && error_size)
      snprintf(error, error_size, "%s", lco_failure_reason_name(program->failure));
   return false;
}

/* The pipeline is a table of named passes run through one runner.  Every pass
 * gets the same timing, IR-size reporting, optional IR dump, mandatory or
 * diagnostic validation, and structured failure recording, so the pipeline has
 * no special cases and a new pass cannot forget the cross-cutting concerns.
 * The order below is the order the compiler has always used. */
struct lco_pass_ctx {
   struct lco_program *program;
   const struct lco_compile_options *options;
   struct lco_binary *out;
   /* Register allocator output, consumed by the info export. */
   unsigned num_sgprs;
   unsigned num_vgprs;
   /* Validate the program after every pass.  The full pipeline sets this in an
    * assertion build (P1-ROB-06); the single-pass test harness leaves it to
    * LCO_VALIDATE_PASSES because its fixtures are deliberately partial. */
   bool validate_every_pass;
   /* A pass named explicitly (lco_pipeline_run_pass) runs even when its
    * default gate is closed: naming it is the request to run it.  The ordered
    * pipeline leaves this false so a gated pass stays out of the product. */
   bool force_gated_pass;
};

/* Assertion builds validate every pass boundary by default, so a new pass
 * cannot land without its invariants being checked. */
static bool
lco_validate_every_pass_default(void)
{
#ifndef NDEBUG
   return true;
#else
   return false;
#endif
}

/* Map a pass's structured failure reason onto the pipeline status.  A pass that
 * returns false without recording a reason gets the caller's fallback recorded
 * for it; the pipeline never matches an error string (F-ROB-2). */
enum lco_status
lco_pass_failure(struct lco_program *program, enum lco_failure_reason fallback,
                 enum lco_status status)
{
   if (program->failure == LCO_FAILURE_NONE)
      program->failure = fallback;
   switch (program->failure) {
   case LCO_FAILURE_INVALID_IR:
      return LCO_ERROR_INVALID_IR;
   case LCO_FAILURE_OUT_OF_MEMORY:
      return LCO_ERROR_OUT_OF_MEMORY;
   case LCO_FAILURE_LANE_COVERAGE_UNPROVEN:
   case LCO_FAILURE_UNSUPPORTED:
      return LCO_ERROR_UNSUPPORTED;
   case LCO_FAILURE_UNENCODABLE:
      return LCO_ERROR_UNENCODABLE;
   case LCO_FAILURE_ATTEMPT_LIMIT:
      return LCO_ERROR_ATTEMPT_LIMIT;
   case LCO_FAILURE_CANCELLED:
      return LCO_ERROR_CANCELLED;
   default:
      return status;
   }
}

typedef enum lco_status (*lco_pass_fn)(struct lco_pass_ctx *ctx, char *error,
                                       size_t error_size);

struct lco_pass {
   const char *name;
   lco_pass_fn run;
   enum lco_compile_stage stage;
   /* Mandatory validation point when options->validate_ir is on (the pre-RA
    * and post-RA contracts).  Every pass is additionally validated when
    * LCO_VALIDATE_PASSES is set. */
   bool contract_validate;
   /* The IR is post-RA from here on, which is a different validation mode. */
   bool after_ra;
   /* Label for options->dump_ir: print the IR after this pass under it. */
   const char *dump_label;
   bool (*postcondition)(const struct lco_program *, char *, size_t);
   bool permutation;
   /* The cached ranges refer to operand definitions, uses and positions. */
   bool preserves_live_ranges;
};

static enum lco_status
lco_pass_optimize(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* Keeps the IR as selected: the optimizer folds, CSEs and sinks almost any
    * cheaply constructed pressure, so a spill test needs the raw shape. */
   if (ctx->options && ctx->options->test_options && ctx->options->test_options->disable_optimize)
      return LCO_SUCCESS;
   const enum lco_status status = lco_optimize_program(ctx->program);
   if (status == LCO_SUCCESS)
      return status;
   if (error && error_size) {
      const char *message = "the optimizer left an invalid program";
      if (status == LCO_ERROR_OUT_OF_MEMORY)
         message = "the optimizer ran out of memory";
      else if (ctx->program->failure == LCO_FAILURE_OPTIMIZE_FIXPOINT)
         message = "the optimizer reached its round limit before confirming convergence";
      snprintf(error, error_size, "%s", message);
   }
   return status;
}

/* A pass that can only fail on memory still owes the caller a diagnostic: an
 * empty message reached the driver as a bare VK_ERROR_OUT_OF_HOST_MEMORY with
 * nothing to log. */
static enum lco_status
lco_pass_oom(struct lco_pass_ctx *ctx, const char *what, char *error,
             size_t error_size)
{
   if (error && error_size)
      snprintf(error, error_size, "%s ran out of memory", what);
   return lco_pass_failure(ctx->program, LCO_FAILURE_OUT_OF_MEMORY,
                           LCO_ERROR_OUT_OF_MEMORY);
}

/* The second check reconstructs the waits from the spill accesses instead of
 * from the placer own bookkeeping, so it can disagree with the model that
 * placed them.  A debug build pays for it by default; LCO_DEBUG_WAIT_MODEL=0
 * turns it off, and a release build only runs it when asked. */
static bool
lco_wait_model_contract_enabled(void)
{
#ifndef NDEBUG
   const char *flag = lco_flag_value(LCO_FLAG_DEBUG_WAIT_MODEL);
   return !flag || strtoul(flag, NULL, 10) != 0;
#else
   return lco_flag_value(LCO_FLAG_DEBUG_WAIT_MODEL) != NULL;
#endif
}

static enum lco_status
lco_pass_verify_hazards(struct lco_pass_ctx *ctx, char *error,
                        size_t error_size)
{
   if (lco_verify_hazard_waits(ctx->program, error, error_size) &&
       (!lco_wait_model_contract_enabled() ||
        lco_validate_spill_waits(ctx->program, error, error_size)))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}



/* Remove dead materializations introduced by predicate placement and spills. */
static enum lco_status
lco_pass_dead_code(struct lco_pass_ctx *ctx, const char *where, char *error,
                   size_t error_size)
{
   if (lco_dce_liveness_program(ctx->program))
      return LCO_SUCCESS;
   if (error && error_size)
      snprintf(error, error_size, "dead code elimination %s failed", where);
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

static enum lco_status
lco_pass_place_gates(struct lco_pass_ctx *ctx, char *error,
                          size_t error_size)
{
   bool changed;
   if (!lco_prepare_instruction_gates(ctx->program, &changed, error,
                             error_size))
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   /* The dead-code pass here exists to remove the instructions mask emission
    * killed.  Emission reports whether it actually changed the instruction set
    * (gate operands bound, fills inserted, copies rewritten or dropped) - an
    * instruction count would miss "removed K, inserted K" - so a shader whose
    * masks only changed pj2 fields skips a full-program liveness build. */
   if (!changed)
      return LCO_SUCCESS;
   return lco_pass_dead_code(ctx, "after mask emission", error, error_size);
}

static enum lco_status
lco_pass_sink_loads(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   (void)error;
   (void)error_size;
   return lco_sink_loads(ctx->program) ? LCO_SUCCESS : LCO_ERROR_OUT_OF_MEMORY;
}

static enum lco_status
lco_pass_schedule(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   (void)error;
   (void)error_size;
   return lco_schedule_program(ctx->program);
}

static enum lco_status
lco_pass_rematerialize(struct lco_pass_ctx *ctx, char *error,
                       size_t error_size)
{
   const bool pressure = ctx->options && ctx->options->enable_pressure_remat;
   const bool ok = pressure ? lco_rematerialize_pressure(ctx->program)
                            : lco_rematerialize_loop_constants(ctx->program);
   if (ok)
      return LCO_SUCCESS;
   return lco_pass_oom(ctx, "loop-constant rematerialization", error,
                       error_size);
}

/* Forward: the lane-spill policy below asks whether the LDS carrier has a
 * launch geometry. */
static unsigned lco_compile_local_total(const struct lco_program *program);

static enum lco_status
lco_pass_lane_spill(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* The lane-mask pass builds a full liveness and clobber index.  Most
    * shaders do not contain a lane-mask temporary at all, so avoid paying that
    * cost when there is no value it could rewrite.  Keep gate in the
    * scan: gated instructions consume a mask through metadata rather than an
    * ordinary source operand. */
   bool has_lane_mask = false;
   for (size_t b = 0; b < ctx->program->block_count && !has_lane_mask; ++b) {
      const struct lco_block *block = ctx->program->blocks[b];
      for (size_t i = 0; i < block->instruction_count && !has_lane_mask; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->gate.kind == LCO_INDEX_TEMP &&
             instr->gate.reg_class == LCO_REG_LANE_MASK) {
            has_lane_mask = true;
            break;
         }
         for (unsigned n = 0; n < instr->num_defs && !has_lane_mask; ++n)
            has_lane_mask = instr->defs[n].kind == LCO_INDEX_TEMP &&
                            instr->defs[n].reg_class == LCO_REG_LANE_MASK;
         for (unsigned n = 0; n < instr->num_srcs && !has_lane_mask; ++n)
            has_lane_mask = instr->srcs[n].kind == LCO_INDEX_TEMP &&
                            instr->srcs[n].reg_class == LCO_REG_LANE_MASK;
      }
   }
   if (!has_lane_mask)
      return LCO_SUCCESS;
   /* A compute stage with a workgroup has the better carrier for a mask that
    * does not fit: LDS, one byte per lane, rebuilt with a compare
    * (lco_ir_spill_lane_masks, which the ir-spill pass below drives).  This
    * pass parks the mask in a *scalar* slot instead, and a parked mask is an
    * ordinary scalar afterwards, so nothing downstream can tell that it belongs
    * to the mask stack: mask_depth200.comp keeps ninety of those slots live to
    * its innermost store and they fill the whole scalar file (measured with
    * LCO_RA_FAIL_LIVE=1: 90 of the 92 live scalars are p_copy of a lane-mask
    * source).  So for compute the capacity story belongs to the LDS spill.
    *
    * This pass still runs when compute needs its *hazard* saves - the sampler
    * and flat switches widen the clobber model beyond the buffer class that is
    * always excluded for compute - because those are saves around an
    * instruction, not capacity parking. */
   const bool lds_carrier =
      ctx->program->stage == MESA_SHADER_COMPUTE &&
      lco_compile_local_total(ctx->program) != 0 &&
      !lco_flag_value(LCO_FLAG_MASK_HAZARD_SAMPLES) &&
      !lco_flag_value(LCO_FLAG_MASK_HAZARD_FLAT);
   if (lds_carrier)
      return LCO_SUCCESS;
   if (lco_spill_lane_masks(ctx->program, error, error_size))
      return LCO_SUCCESS;
   if (ctx->program->failure == LCO_FAILURE_LANE_MASK_EXHAUSTED)
      return LCO_ERROR_UNSUPPORTED;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

/* Invocations per workgroup, clamped to what the LDS layout accepts.  The
 * spill sizes every slot one word per invocation, so a 2D or 3D workgroup has
 * that many words per slot even though local_size[0] names only one axis. */
static unsigned
lco_compile_local_total(const struct lco_program *program)
{
   if (!program->local_size[0] && !program->local_size[1] &&
       !program->local_size[2])
      /* Unknown: some shaders take the workgroup size as a specialization
       * constant, so it is not known when the shader is compiled.  Zero tells
       * the spill to refuse rather than assume one invocation per workgroup. */
      return 0;
   uint64_t total = 1;
   for (unsigned d = 0; d < 3; ++d) {
      const uint32_t size = program->local_size[d] ? program->local_size[d] : 1u;
      total *= size;
   }
   return total > 1024u ? 1024u : (unsigned)total;
}

/* The largest batch one attempt may ask for.  A batch has to be able to cover
 * the whole set the allocator is holding, or each attempt buys one
 * instruction of headroom: measured on matmul_q8_0_q8_1_s, batches of 96
 * parked 96 values out of a held set of 135 and the refusal advanced from
 * 95/16 to 95/18 - one instruction per attempt, with the reload temporaries
 * the rewrite adds paying for what it freed.  The slot table is the real
 * limit (LCO_SPILL_SLOT_SLOTS, 256), so the batch may as well be able to fill
 * it. */
#define LCO_SPILL_BATCH_MAX 192u
/* Count the values crossing a backedge for the spill diagnostics. The walk
 * allocator also considers fixed registers, tuples and CFG live-out when
 * deciding whether a physical register can be reused. */
static unsigned
lco_count_carried(const struct lco_program *program)
{
   const uint32_t temps = program ? program->next_temp : 0;
   if (!temps)
      return 0;
   uint32_t *def_block = malloc((size_t)temps * sizeof(*def_block));
   uint32_t *pin_end = malloc((size_t)temps * sizeof(*pin_end));
   bool *carried = calloc(temps, sizeof(*carried));
   unsigned pinned = 0;
   if (def_block && pin_end && carried &&
       lco_first_defs(program, NULL, def_block, NULL) &&
       lco_program_mark_loop_carried(program, def_block, carried, pin_end))
      for (uint32_t t = 0; t < temps; ++t)
         if (carried[t] && pin_end[t] != UINT32_MAX)
            ++pinned;
   free(def_block);
   free(pin_end);
   free(carried);
   return pinned;
}
/* Lane-mask temporaries the program defines.  The parking target is the
 * *live* masks above the window and live <= defined, so a program with no more
 * definitions than the window holds cannot have anything to park - which is
 * what lets both the classifier below and the mask-parking call itself skip a
 * full liveness build on the value-driven shapes (pressure_spill and
 * local2d_spill define a single mask temporary each). */
static unsigned
lco_count_lane_mask_defs(const struct lco_program *program)
{
   unsigned masks = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block)
         continue;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            masks += instr->defs[d].kind == LCO_INDEX_TEMP &&
                     instr->defs[d].reg_class == LCO_REG_LANE_MASK;
      }
   }
   return masks;
}

/* WP-21c step 1: which pressure drives the proactive spill?
 *
 * Two cheap counts, no liveness build: the lane-mask temporaries the program
 * defines against the mask window, and the VGPR temporaries against the vector
 * file.  A program whose masks alone exceed the window is mask-driven by
 * construction - the only useful work the proactive spill has there is parking
 * masks, and the allocator's mask_retry does that on demand at the capacity the
 * refusal names (mask_depth200: 112 parked up front and 4 more by the rescue,
 * 148 ms for work the allocator then repeats).  Everything else keeps the old
 * order and the old product.
 *
 * Step 1 only prints the classification (LCO_IR_SPILL_STATS=1) and changes no
 * behaviour: the wiring is step 2, after the corpus confirms the split. */
enum lco_ir_spill_driver {
   LCO_IR_SPILL_DRIVER_NONE,
   LCO_IR_SPILL_DRIVER_LANE_MASK,
   LCO_IR_SPILL_DRIVER_VALUE,
};

static enum lco_ir_spill_driver
lco_ir_spill_driver(const struct lco_program *program, unsigned *masks_out,
                    unsigned *window_out, unsigned *vgpr_temps_out)
{
   const unsigned masks = lco_count_lane_mask_defs(program);
   unsigned vgpr_temps = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block)
         continue;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            vgpr_temps += instr->defs[d].kind == LCO_INDEX_TEMP &&
                          instr->defs[d].reg_class == LCO_REG_VGPR;
      }
   }
   const unsigned window = lco_lane_mask_capacity(program);
   if (masks_out)
      *masks_out = masks;
   if (window_out)
      *window_out = window;
   if (vgpr_temps_out)
      *vgpr_temps_out = vgpr_temps;
   if (masks <= window)
      return vgpr_temps ? LCO_IR_SPILL_DRIVER_VALUE : LCO_IR_SPILL_DRIVER_NONE;
   /* Counting the mask *definitions* is not enough: a long single-block
    * program defines one mask per region and the defs are dead immediately
    * (the 260-value pressure fixture defines 286 of them and holds 260 vector
    * values live), so the count says "mask-driven" about a vector-pressure
    * program.  The question the spill answers is a *live* one, so ask the same
    * model the spill asks: the lane-mask peak over the live ranges.  Only
    * programs whose def count already exceeds the window pay for the build. */
   struct lco_live_ranges ranges = {0};
   unsigned mask_peak = 0;
   if (lco_live_ranges_build(program, &ranges)) {
      uint32_t at_b = 0, at_i = 0;
      (void)lco_ir_spill_class_pressure(program, &ranges, LCO_REG_LANE_MASK,
                                        &mask_peak, &at_b, &at_i);
      lco_live_ranges_finish(&ranges);
   }
   if (mask_peak > window)
      return LCO_IR_SPILL_DRIVER_LANE_MASK;
   return vgpr_temps ? LCO_IR_SPILL_DRIVER_VALUE : LCO_IR_SPILL_DRIVER_NONE;
}

static enum lco_status
lco_pass_ir_spill(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* LCO_IR_SPILL_FORCE is the measurement knob that drives the spill on a
    * program the allocator can already handle; it implies the pass. */
   if (!lco_flag_enabled(LCO_FLAG_IR_SPILL_FORCE) &&
       !(lco_flag_enabled(LCO_FLAG_RA_IR_SPILL) && lco_flag_value(LCO_FLAG_VGPR_RESERVE)))
      return LCO_SUCCESS;
   /* The spill's slot stride is one word per *invocation*, and v0 (the lane id
    * the address is built from) runs over the flattened workgroup, so the
    * number that sizes the region is the product of the three dimensions, not
    * local_size[0].  Passing only dimension 0 made every slot of a 2D/3D
    * workgroup overlap the next one: measured on
    * dEQP-VK.compute.pipeline.basic.copy_ssbo_to_image_large (local size 2x4),
    * where the reload of one slot returned another slot's word and the queued
    * packet never retired. */
   const unsigned local = lco_compile_local_total(ctx->program);
   bool changed = false;
   bool mask_changed = false;
   /* The LDS spill reserves headroom because a compute shader at 233..256 live
    * values is about to fail anyway (the reloads it adds need registers).  A
    * vertex shader's scratch budget is the whole file: without a staged window
    * it cannot be rescued at all, so the proactive pass may only take it when
    * it genuinely does not fit. */
   unsigned spill_reserve =
      ctx->program->stage == MESA_SHADER_COMPUTE ? 24u : 0u;
   /* LCO_VGPR_RESERVE=n moves the proactive spill's target, which is the
    * instruction-for-occupancy trade: a larger reserve parks more values (more
    * reloads) and leaves more of the vector file free for other waves. */
   {
      const char *reserve = lco_flag_value(LCO_FLAG_VGPR_RESERVE);
      if (reserve && *reserve && spill_reserve) {
         const unsigned long requested = strtoul(reserve, NULL, 0);
         if (requested < lco_vgpr_limit(ctx->program))
            spill_reserve = (unsigned)requested;
      }
   }
   /* The vertex stage's scratch carrier is a driver contract: only a compile
    * that was told the window is staged may park values there, because a
    * shader that read an unstaged descriptor would fault instead of failing. */
   const uint32_t scratch_offset =
      ctx->options && ctx->options->abi.graphics_scratch_staged
         ? LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET
         : 0;
   /* Leave headroom: every spilled value adds a three-instruction address
    * sequence plus a reload per use, and those temporaries are live for a few
    * instructions each.  Spilling exactly peak - 256 put the allocator back at
    * the limit (measured 253 live with the 300-value fixture). */
   /* WP-21c: parking masks needs masks above the window.  The call used to run
    * on every compute shader and paid a full liveness + live-range build even
    * when the program defines fewer lane-mask temporaries than the window holds
    * (value-driven shapes: one mask temporary), where the function cannot park
    * anything by construction. */
   const unsigned mask_window = lco_lane_mask_capacity(ctx->program);
   const unsigned mask_defs = lco_count_lane_mask_defs(ctx->program);
   if (ctx->program->stage == MESA_SHADER_COMPUTE && mask_defs <= mask_window) {
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr,
                 "ir-spill: mask parking skipped: %u lane-mask temporaries fit "
                 "the %u-slot window%c",
                 mask_defs, mask_window, 10);
   } else if (ctx->program->stage == MESA_SHADER_COMPUTE) {
      char mask_error[192] = {0};
      if (!lco_ir_spill_lane_masks(ctx->program, mask_window, local, false,
                                   &mask_changed, mask_error,
                                   sizeof(mask_error))) {
         if (error && error_size)
            snprintf(error, error_size, "%s",
                     mask_error[0] ? mask_error : "lane-mask LDS spill failed");
         if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
            lco_print_program(ctx->program, stderr);
         return lco_pass_failure(ctx->program,
                                 ctx->program->failure != LCO_FAILURE_NONE
                                    ? ctx->program->failure
                                    : LCO_FAILURE_INVALID_IR,
                                 LCO_ERROR_INVALID_IR);
      }
   }
   /* The private scratch segment and the workgroup LDS segment are independent
    * carriers.  A NIR scratch-spill attempt may reduce pressure without
    * making the remaining values ineligible for LDS; the LDS layout below
    * accounts for its own 128 KiB reservation and fails closed if it cannot
    * fit. */
   if (!lco_ir_spill_program(ctx->program, spill_reserve, local, UINT32_MAX,
                             UINT32_MAX, 0, scratch_offset, &changed, error,
                             error_size)) {
      /* The spill refuses before it rewrites anything, so this dump is the
       * program the allocator would have had to place. */
      if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
         lco_print_program(ctx->program, stderr);
      /* LDS spill is only one carrier.  A large workgroup can make even a
       * modest number of live values exceed the per-group LDS budget; keep
       * that resource refusal distinct so compute can retry via private
       * scratch. */
      return lco_pass_failure(
         ctx->program,
         ctx->program->failure != LCO_FAILURE_NONE
            ? ctx->program->failure
            : LCO_FAILURE_INVALID_IR,
         LCO_ERROR_INVALID_IR);
   }
   return LCO_SUCCESS;
}

/* A failed rewrite invalidates the demand from the preceding placement. */
static bool
lco_retry_failed(struct lco_pass_ctx *ctx, struct lco_ra_demand *demand,
                 enum lco_failure_reason *reason, enum lco_failure_reason failure,
                 char *error, size_t error_size, const char *detail)
{
   *reason = ctx->program->failure = failure;
   *demand = ctx->program->ra.demand = (struct lco_ra_demand){0};
   if (error && error_size)
      snprintf(error, error_size, "%s", detail && detail[0] ? detail : lco_failure_reason_name(failure));
   return false;
}

/* Keep the virtual program that produced the demand while changing carriers.
 * The reported instruction coordinates and interfering values belong to that
 * program, including any reloads inserted in earlier rounds. */
static bool
lco_relieve_scalar_pressure(struct lco_pass_ctx *ctx, struct lco_scalar_plan **scalar,
                           struct lco_ra_demand *demand, enum lco_failure_reason *reason,
                           char *error, size_t error_size)
{
   struct lco_program *work = ctx->program;
   const unsigned local = lco_compile_local_total(work);
   const unsigned mask_capacity = lco_lane_mask_capacity(work);
   const unsigned initial_shrink = work->spill_prologue.mask_window_shrink;
   unsigned shrink = MAX2(demand->request_width, 4);
   unsigned mask_rounds = 0, scalar_rounds = 0;
   bool try_masks = work->stage == MESA_SHADER_COMPUTE && local;

   while (demand->valid && demand->reg_class == LCO_REG_SGPR) {
      try_masks = try_masks && shrink < mask_capacity && mask_rounds < 8;
      if (!try_masks && scalar_rounds == 8)
         break;
      if (!lco_program_start_attempt(work, error, error_size)) {
         *reason = work->failure;
         *demand = work->ra.demand;
         break;
      }

      bool changed = false;
      char detail[192] = {0};
      work->failure = LCO_FAILURE_NONE;
      if (try_masks) {
         ++mask_rounds;
         const unsigned saved_shrink = work->spill_prologue.mask_window_shrink;
         work->spill_prologue.mask_window_shrink = initial_shrink + shrink;
         if (!lco_ir_spill_lane_masks(work, mask_capacity - shrink, local, false,
                                      &changed, detail, sizeof(detail))) {
            if (work->failure != LCO_FAILURE_SPILL_LDS_CAPACITY)
               return lco_retry_failed(ctx, demand, reason,
                                       work->failure ? work->failure : LCO_FAILURE_INVALID_IR,
                                       error, error_size, detail);
            /* The LDS capacity check precedes all edits. Continue with the
             * same intervals and the last committed backing budget. */
            work->spill_prologue.mask_window_shrink = saved_shrink;
            try_masks = false;
            continue;
         }
         if (!changed) {
            work->spill_prologue.mask_window_shrink = saved_shrink;
            /* Double the reduction on the next visit. */
            shrink *= 2;
            continue;
         }
      } else {
         ++scalar_rounds;
         if (!lco_apply_scalar_splits(work, *scalar, &changed, detail, sizeof(detail)))
            return lco_retry_failed(ctx, demand, reason, work->failure, error, error_size, detail);
         if (!changed)
            break;
      }

      if (lco_ra_place_with_scalar_plan(work, &ctx->num_sgprs, &ctx->num_vgprs, scalar, error, error_size))
         return true;
      *reason = work->failure;
      *demand = work->ra.demand;
      shrink += MAX2(demand->request_width, 4);
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr, "scalar pressure after %s: %s\n", try_masks ? "mask spill" : "demotion",
                 error && error[0] ? error : lco_failure_reason_name(*reason));
   }
   return false;
}

static long
lco_retry_budget_us(void)
{
   const char *value = lco_flag_value(LCO_FLAG_RA_RETRY_BUDGET_US);
   char *end = NULL;
   const long parsed = value ? strtol(value, &end, 0) : -1;
   const bool usable = value && end && end != value && *end == '\0' &&
                       parsed >= 0;
   return usable ? parsed : 1000000L;
}

static enum lco_status
lco_regalloc_with_spills(struct lco_pass_ctx *ctx, struct lco_scalar_plan **scalar, char *error, size_t error_size)
{
   /* LCO_IR_SPILL_STATS: what the allocator receives and whether the retry
    * below is armed.  "ir-spill=0" means LCO_RA_IR_SPILL turned the pass off,
    * so a refusal is final for this program - that distinction used to be
    * invisible, and a leaked LCO_RA_IR_SPILL=0 in the unit-test process looked
    * exactly like a shader the spill could not rescue. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      fprintf(stderr, "regalloc: blocks=%zu temps=%u ir-spill=%d%c",
              ctx->program->block_count, ctx->program->next_temp,
              (int)lco_flag_enabled(LCO_FLAG_RA_IR_SPILL), 10);
      unsigned masks = 0, window = 0, vgpr_temps = 0;
      const enum lco_ir_spill_driver driver =
         lco_ir_spill_driver(ctx->program, &masks, &window, &vgpr_temps);
      fprintf(stderr, "classifier: %s (lane-mask temps=%u window=%u vgpr "
                      "temps=%u)%c",
              driver == LCO_IR_SPILL_DRIVER_LANE_MASK ? "lane-mask-driven"
              : driver == LCO_IR_SPILL_DRIVER_VALUE ? "value-driven"
                                                    : "no-pressure",
              masks, window, vgpr_temps, 10);
   }
   if (!lco_flag_enabled(LCO_FLAG_RA_IR_SPILL)) {
      if (lco_ra_place_prepared(ctx->program, &ctx->num_sgprs, &ctx->num_vgprs,
                               error, error_size))
         return LCO_SUCCESS;
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   }
   if (lco_ra_place_with_scalar_plan(ctx->program, &ctx->num_sgprs, &ctx->num_vgprs, scalar, error, error_size))
      return LCO_SUCCESS;
   struct lco_ra_demand demand = ctx->program->ra.demand;
   enum lco_failure_reason reason = ctx->program->failure;
   if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
      lco_print_program(ctx->program, stderr);
   /* Demand and live-range diagnostics refer to the same virtual stream. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      size_t instruction_count = 0;
      for (size_t b = 0; b < ctx->program->block_count; ++b)
         if (ctx->program->blocks[b])
            instruction_count += ctx->program->blocks[b]->instruction_count;
      unsigned model_peak = 0;
      struct lco_live_ranges ranges = {0};
      if (lco_live_ranges_build(ctx->program, &ranges)) {
         (void)lco_ir_spill_pressure(ctx->program, &ranges, &model_peak, NULL,
                                     NULL);
         for (int c = 0; c < LCO_REG_CLASS_COUNT; ++c) {
            unsigned peak = 0;
            uint32_t at_b = 0, at_i = 0;
            if (!lco_ir_spill_class_pressure(ctx->program, &ranges,
                                             (enum lco_reg_class)c, &peak,
                                             &at_b, &at_i))
               continue;
            fprintf(stderr, "regalloc-class[%d]: peak=%u at=%u/%u%c", c, peak,
                    at_b, at_i, 10);
         }
         lco_live_ranges_finish(&ranges);
      }
      struct lco_live_pressure pressure = {0};
      if (lco_live_pressure_build(ctx->program, &pressure) &&
          demand.pressure_block < pressure.block_count) {
         const uint32_t *before =
            lco_live_pressure_before(&pressure, demand.pressure_block,
                                     demand.pressure_instr);
         const uint32_t *after =
            lco_live_pressure_after(&pressure, demand.pressure_block,
                                    demand.pressure_instr);
         if (before && after)
            fprintf(stderr,
                    "regalloc-at-failure: before=%u,%u,%u,%u "
                    "after=%u,%u,%u,%u (sgpr,vgpr,lm,scc)%c",
                    before[0], before[1], before[2], before[3], after[0],
                    after[1], after[2], after[3], 10);
         lco_live_pressure_finish(&pressure);
      }
      fprintf(stderr,
              "regalloc-fail: blocks=%zu instructions=%zu temps=%u "
              "demand valid=%d class=%d required=%u available=%u live=%u "
              "free=%u largest_run=%u fragmented=%d at=%u/%u model_peak=%u%c",
              ctx->program->block_count, instruction_count, ctx->program->next_temp,
              (int)demand.valid, (int)demand.reg_class, demand.required,
              demand.available, demand.live, demand.free_slots,
              demand.largest_run, (int)demand.fragmented,
              demand.pressure_block, demand.pressure_instr, model_peak, 10);
   }
   /* LCO_RA_FAIL_LIVE: what fills the file at the instruction the allocator
    * refused, by class and defining opcode.  "The scalar file is full" is a
    * symptom; which values fill it is the question that decides whether a spill,
    * a placement change or a selector change can help, and guessing it has cost
    * three rounds of spill work (WORKLOG round 41: the failing instruction of
    * mask_depth200.comp holds 92 ordinary scalars and no lane mask at all, so
    * every mask the spill parked there relieved nothing). */
   if (lco_flag_value(LCO_FLAG_RA_FAIL_LIVE) &&
       demand.valid && demand.pressure_block < ctx->program->block_count) {
      struct lco_liveness liveness = {0};
      const uint32_t temp_count = ctx->program->next_temp;
      const struct lco_instr **defs =
         temp_count ? calloc(temp_count, sizeof(*defs)) : NULL;
      if (defs && lco_liveness_build(ctx->program, &liveness) &&
          lco_first_defs(ctx->program, defs, NULL, NULL)) {
         struct lco_fail_live_bucket {
            unsigned reg_class;
            enum lco_opcode opcode;
            bool spill_owned;
            /* The class of the defining instruction's first source: a move
             * chain that carries a lane mask through the scalar file is a
             * different problem from an address computation, and the opcode
             * alone cannot tell them apart (both are p_copy). */
            unsigned src_class;
            unsigned count;
         } buckets[24];
         unsigned bucket_count = 0, live_total = 0, spill_owned = 0;
         unsigned class_total[LCO_REG_CLASS_COUNT] = {0};
         const uint32_t watermark = ctx->program->spill_prologue.watermark;
         for (uint32_t t = 0; t < temp_count; ++t) {
            if (!lco_liveness_live_in(&liveness, demand.pressure_block, t) ||
                !defs[t])
               continue;
            const unsigned cls = liveness.temp_class[t];
            if (cls >= LCO_REG_CLASS_COUNT)
               continue;
            ++live_total;
            ++class_total[cls];
            const bool owned = watermark && t >= watermark;
            if (owned)
               ++spill_owned;
            const unsigned src_class =
               defs[t]->num_srcs && defs[t]->srcs[0].kind == LCO_INDEX_TEMP
                  ? defs[t]->srcs[0].reg_class
                  : LCO_REG_CLASS_COUNT;
            unsigned b = 0;
            for (; b < bucket_count; ++b)
               if (buckets[b].reg_class == cls &&
                   buckets[b].opcode == defs[t]->opcode &&
                   buckets[b].spill_owned == owned &&
                   buckets[b].src_class == src_class)
                  break;
            if (b == bucket_count) {
               if (bucket_count == ARRAY_SIZE(buckets))
                  continue;
               buckets[bucket_count++] = (struct lco_fail_live_bucket){
                  .reg_class = cls,
                  .opcode = defs[t]->opcode,
                  .spill_owned = owned,
                  .src_class = src_class,
               };
            }
            ++buckets[b].count;
         }
         fprintf(stderr,
                 "ra-fail-live: point=%u/%u live=%u spill-owned=%u "
                 "(sgpr,vgpr,lm,scc)=%u,%u,%u,%u%c",
                 demand.pressure_block, demand.pressure_instr, live_total,
                 spill_owned, class_total[0], class_total[1], class_total[2],
                 class_total[3], 10);
         for (unsigned b = 0; b < bucket_count; ++b) {
            for (unsigned c = b + 1; c < bucket_count; ++c)
               if (buckets[c].count > buckets[b].count) {
                  const struct lco_fail_live_bucket swap = buckets[b];
                  buckets[b] = buckets[c];
                  buckets[c] = swap;
               }
            fprintf(stderr, "  class=%u src=%d %-20s %u%s%c",
                    buckets[b].reg_class,
                    buckets[b].src_class < LCO_REG_CLASS_COUNT
                       ? (int)buckets[b].src_class
                       : -1,
                    lco_opcode_infos[buckets[b].opcode].name, buckets[b].count,
                    buckets[b].spill_owned ? " (spill)" : "", 10);
         }
      }
      free(defs);
      lco_liveness_finish(&liveness);
   }
   if (ctx->program->work && ctx->program->work->status != LCO_SUCCESS)
      return ctx->program->work->status;

   if (!demand.valid || reason == LCO_FAILURE_SPILL_LDS_CAPACITY)
      return lco_pass_failure(ctx->program, reason, LCO_ERROR_INVALID_IR);
   struct lco_program *work = ctx->program;
   if (demand.reg_class == LCO_REG_SGPR &&
       lco_relieve_scalar_pressure(ctx, scalar, &demand, &reason, error, error_size))
      return LCO_SUCCESS;
   if (!demand.valid || (work->work && work->work->status != LCO_SUCCESS))
      return lco_pass_failure(work, reason, LCO_ERROR_INVALID_IR);
   /* Headroom the spill keeps for the address and reload temporaries it adds,
    * in slots: it is both what lco_ir_spill_program is told it may not use and
    * what the retry's target is measured against. */
   /* A reload has an address and a result temporary, and the store keeps the
    * original value live through its own wait.  Keep a small reserve for that
    * transient pressure, while leaving most of the register file available to
    * the shader.  A large reserve makes every retry spill more values even
    * when the allocator's failure did not change, inflating the program. */
   const uint32_t scratch_offset =
      ctx->options && ctx->options->abi.graphics_scratch_staged
         ? LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET
         : 0;
   const bool vertex_scratch =
      ctx->program->stage == MESA_SHADER_VERTEX && scratch_offset != 0;
   const unsigned spill_reserve = 8u;
   /* The spill parks values in LDS, and the region is addressed by the
    * flattened invocation id and sized by the workgroup: a graphics stage has
    * no workgroup, so no retry can help it and the loop below never runs for
    * one.  The allocator's message cannot carry the explanation - its
    * buffer is already full with the numbers that matter - so the reason lives
    * in lco_spill.c next to the layout it comes from. */
   /* The LDS carrier exists for compute only (lco_spill.c gates on the same
    * stage), and it needs the workgroup that sizes the slot table. */
   const bool lds_possible =
      ctx->program->stage == MESA_SHADER_COMPUTE &&
      lco_compile_local_total(ctx->program) != 0;
   const bool spill_possible = lds_possible || vertex_scratch;
   if (!spill_possible && demand.valid &&
       demand.reg_class == LCO_REG_VGPR && error && error_size) {
      /* Replace the allocator's message rather than appending to it: its
       * buffer is full with the numbers, and the sentence it ends with - "a
       * spill or retry is required" - describes a rescue this stage does not
       * have.  What it does need to say is how much was wanted and why the
       * compute spill cannot help. */
      if (ctx->program->stage == MESA_SHADER_VERTEX)
         snprintf(error, error_size,
                  "the shader wants %u VGPRs at once and the file has %u; a "
                  "vertex stage is rescued through the scratch window and "
                  "this compile did not stage it",
                  demand.required, demand.available);
      else
         snprintf(error, error_size,
                  "the shader wants %u VGPRs at once and the file has %u; the "
                  "LDS spill only exists for compute, so this stage cannot be "
                  "rescued",
                  demand.required, demand.available);
   }
   unsigned stagnant_retries = 0;
   /* The model peak of the previous round, so a round that lowers it counts as
    * progress even when the allocator fails at the same instruction.  On
    * matmul_q8_0_q8_1_s the refusal stayed near 103/0 for five rounds while the
    * peak fell 415 -> 220 and the carried set 303 -> 131, which the position
    * test alone read as stagnation. */
   unsigned last_ours_peak = UINT32_MAX;
   /* The batch this round asks the spill for; grown between rounds (see
    * below), so it lives outside the loop. */
   unsigned want = 0;
   const bool trace_retry = lco_flag_value(LCO_FLAG_IR_SPILL_STATS) != NULL;
   /* The budget is a bound, not a diagnostic: it used to be read only when the
    * statistics switch was on, so the worst case below was unbounded in every
    * shipping build.  Each round rewrites the IR and re-runs placement, and the
    * measurement that motivated the flag was a capture spending twenty rounds
    * to move the same peak a few values. */
   const int64_t retry_start = os_time_get();
   const long retry_budget_us = lco_retry_budget_us();
   const unsigned retry_attempts = lco_retry_attempts();
   /* A structured parallel-copy failure can need several batches even when
    * scalar liveness is already below the file: every batch removes a group
    * of values from the allocator's interference graph, while the added
    * reloads consume a few transient registers.  Eight batches were enough
    * for the small probes but stopped matmul_f16_s at 253/252 with plenty of
    * the 128 KiB LDS window still unused.  Keep the bound finite and let the
    * spill layout fail closed when the carrier is exhausted. */
   for (unsigned attempt = 0; attempt < retry_attempts && spill_possible;
        ++attempt) {
      if (!demand.valid || demand.reg_class != LCO_REG_VGPR)
         break;
      if (!lco_program_start_attempt(work, error, error_size)) {
         reason = work->failure;
         demand = work->ra.demand;
         break;
      }
      {
         const int64_t elapsed_us = os_time_get() - retry_start;
         if (retry_budget_us > 0 && elapsed_us > retry_budget_us) {
            if (trace_retry)
               fprintf(stderr,
                       "retry[%u]: elapsed %" PRId64 " us, budget %ld us exhausted\n",
                       attempt, elapsed_us, retry_budget_us);
            reason = demand.valid ? LCO_FAILURE_OUT_OF_MEMORY
                                  : ctx->program->failure;
            break;
         }
      }
      /* A fragmented request is a placement problem, not a count problem: the
       * file already had as many free slots as the group needed, they were just
       * not in one aligned run.  Parking values lowers the count, so it can only
       * spend attempts here - there is nothing for the spill to do. */
      if (demand.fragmented)
         break;
      const unsigned deficit = demand.required > demand.available
                                  ? demand.required - demand.available
                                  : 1u;
      const uint32_t at_block = demand.pressure_block;
      const uint32_t at_instr = demand.pressure_instr;
      const unsigned local = lco_compile_local_total(work);
      char spill_error[192] = {0};
      bool changed = false;
      work->ra.demand.valid = false;
      const unsigned target = lco_vgpr_limit(ctx->program) - spill_reserve;
      /* The spill chooses its own set from the measured pressure and reports
       * what it achieved (see lco_ir_spill_select), so the retry only has to
       * say how much relief to buy.  That number is the model's own peak over
       * the target, not the allocator's "slots in use": the latter is saturated
       * by construction on a refusal - every ordinary slot is in use, that is
       * what a refusal means - so it reads "249 of 249" whether the round
       * parked ninety values or none.  Measured on the llama.cpp capture
       * (matmul_q8_0_q8_1_s, record 12): model peak 453, walk occupancy 249,
       * and the old formula asked for 17 values per round because it sized the
       * batch from the saturated count; six rounds lowered the model peak to
       * 314 while the walk still held all 249, and the twenty-second budget
       * expired before the peak reached the target.  The peak is recomputed
       * every round, so the batch shrinks as the peak falls and the loop closes
       * on the one signal the rewrite actually moves.
       *
       * The cap keeps a single batch inside the LDS window: a parked value
       * costs a 512-byte slot plus the address and reload temporaries of each
       * of its reads, and 192 values per round filled 114 KiB of the 128 KiB
       * carrier in five rounds while the carried set was still falling. */
      unsigned pre_peak = 0;
      {
         uint32_t peak_block = 0, peak_instr = 0;
         struct lco_live_ranges pre_ranges = {0};
         if (lco_live_ranges_build(work, &pre_ranges)) {
            (void)lco_ir_spill_pressure(work, &pre_ranges, &pre_peak,
                                        &peak_block, &peak_instr);
            lco_live_ranges_finish(&pre_ranges);
         }
      }
      /* A peak at or under the target while the allocator still refuses is the
       * one statement that more parking cannot help: the values left are held
       * by pins the rewrite does not own, so another batch only moves the
       * refusal to the next instruction.  Fail closed instead of spending the
       * budget on it. */
      if (pre_peak && pre_peak <= target)
         break;
      {
         const unsigned over = pre_peak > target ? pre_peak - target : 0u;
         want = over + 4u;
         if (want > 96u)
            want = 96u;
         if (want < 8u)
            want = 8u;
      }
      /* The floor does not grow.  It used to double every round because the
       * demand it was sized from is saturated: a round that parked two
       * hundred values and a round that parked one report the same numbers,
       * so the only way to tell them apart was to ask for more.  The
       * selection can now measure the point itself (the allocator set plus
       * the definition tail), so it stops at its own objective and a large
       * floor only makes it over-park: 192 values per round filled the
       * whole LDS window (896 slots, 114 KiB) in five rounds while the
       * carried set was still falling. */
      const uint32_t spill_at_block = at_block;
      const uint32_t spill_at_instr = at_instr;
      const bool spill_ok =
         lco_ir_spill_program(work, spill_reserve, local, spill_at_block,
                              spill_at_instr, want, scratch_offset, &changed,
                              spill_error, sizeof(spill_error));
      /* Measured whether or not the statistics are on: the peak of the program
       * the last batch produced is how this loop tells a round that helped from
       * one that did not (see the stagnation guard below). */
      unsigned ours = 0;
      {
         uint32_t pb = 0, pi = 0;
         struct lco_live_ranges r = {0};
         if (lco_live_ranges_build(work, &r)) {
            (void)lco_ir_spill_pressure(work, &r, &ours, &pb, &pi);
            lco_live_ranges_finish(&r);
         }
      }
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
         fprintf(stderr,
                 "retry[%u]: want=%u deficit=%u at=%u/%u req=%u avail=%u "
                 "ra_live=%u ours_peak=%u carried=%u shared=%u "
                 "ok=%d changed=%d err='%s'\n",
                 attempt, want, deficit, at_block, at_instr, demand.required,
                 demand.available, demand.live, ours,
                 lco_count_carried(work), work->shared_size,
                 (int)spill_ok, (int)changed, spill_error);
      }
      if (!spill_ok) {
         if (work->failure != LCO_FAILURE_NONE) {
            reason = work->failure;
            demand = work->ra.demand;
         }
         if (error && error_size && spill_error[0])
            snprintf(error, error_size, "%s", spill_error);
         break;
      }
      if (!changed)
         break;
      /* LCO_DUMP_SPILLED_IR: the program the batch produced, while the temp
       * identities are still visible.  The post-RA dump cannot answer "does
       * every reload read the value it was parked for", because register names
       * have replaced the temps by then, and that question is the one a wedge
       * on a deeply spilled shader has to be answered with. */
      if (lco_flag_enabled(LCO_FLAG_DUMP_SPILLED_IR)) {
         fprintf(stderr, "--- spilled IR (attempt %u) ---\n", attempt);
         lco_print_program(work, stderr);
      }
      if (lco_ra_place_prepared(work, &ctx->num_sgprs, &ctx->num_vgprs, error, error_size))
         return LCO_SUCCESS;
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr, "retry[%u]: allocator refused: %s\n", attempt, error);
      const struct lco_ra_demand next_demand = work->ra.demand;
      /* Progress is the refusal moving, not the numbers changing.  The
       * numbers cannot change: required/available are the file, live is
       * "every slot in use", so a round that parks two hundred values and
       * a round that parks none report the same demand.  What does move is
       * where the walk ran out, and on matmul_q8_0_q8_1_s it moved a
       * hundred instructions per batch (95/16 -> 104/5 -> 105/2) while the
       * demand stood still - so the old comparison called every one of
       * those rounds stagnant and stopped the loop after six. */
      const bool no_ra_progress =
         demand.valid == next_demand.valid &&
         (!demand.valid ||
          (demand.reg_class == next_demand.reg_class &&
           demand.required == next_demand.required &&
           demand.available == next_demand.available &&
           demand.live == next_demand.live &&
           demand.pressure_block == next_demand.pressure_block &&
           demand.pressure_instr == next_demand.pressure_instr));
      demand = next_demand;
      reason = work->failure;
      /* A tuple failure can keep the same demand while a second batch at the
       * same RA point changes the interfering values.  Allow a few such
       * batches, then fail closed instead of spending an unbounded amount of
       * time rebuilding an unchanged shader.
       *
       * This guard used to apply from the first round, and that is what made
       * matmul_q8_0_q8_1_s unbuildable: the demand it compares is saturated by
       * construction (required/available are the file's size, live is "all
       * slots in use"), so *every* round looks stagnant whether it parked one
       * value or fifty.  It now only fires once the batch has reached its cap
       * and cannot grow any more, which is a real statement that more parking
       * does not help.  The vertex path keeps the old rule: its carrier is one
       * fixed scratch window, so a bigger batch buys nothing there. */
      const bool peak_fell = ours < last_ours_peak;
      last_ours_peak = ours;
      /* Asking for the largest batch and still not bringing the peak down is a
       * statement that more parking cannot help: the values that remain are all
       * live at the same instruction, so every one of them is replaced by a
       * reload of the same value at the same point.  The moving refusal point is
       * not progress - on a 12x12 accumulator block it wandered 169 -> 192 -> 753
       * while the peak rose 365 -> 436 and the allocator refused identically for
       * thirteen rounds, 13.9 s of a compile that then failed anyway.  The
       * demand comparison is kept as a second signal, not as a precondition:
       * matmul_q8_0_q8_1_s reports the same demand every round while its peak
       * falls 415 -> 220, which is why the peak is what this test reads. */
      /* Stagnation is "neither signal moved".  They answer different questions:
       * the model peak says how much pressure is left to remove, the demand
       * says where the walk ran out.  A round that leaves one of them unchanged
       * has still bought something, and a round that moves neither is the point
       * at which more parking is guessing.  no_ra_progress used to be computed
       * here and then never read - the guard could only see the peak - so this
       * is the second signal the comment above always claimed it was. */
      const bool moved = peak_fell || !no_ra_progress;
      if (!moved) {
         if (++stagnant_retries >= 3) {
            break;
         }
      } else {
         stagnant_retries = 0;
      }
   }
   /* Report what the allocator actually hit: the retry must not turn an
    * exhausted register file into "invalid IR", which would send the caller
    * looking for a bug in the shader instead of at the pressure. */
   ctx->program->failure = reason;
   ctx->program->ra.demand = demand;
   return lco_pass_failure(ctx->program, reason, LCO_ERROR_INVALID_IR);
}

static enum lco_status
lco_pass_regalloc(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   struct lco_scalar_plan *scalar = NULL;
   enum lco_status status = lco_regalloc_with_spills(ctx, &scalar, error, error_size);
   lco_scalar_plan_destroy(scalar);
   return status;
}

/* What the allocation produced, checked as facts about the stream (P1 of the
 * register-allocation review).  It runs right behind the allocator, before any
 * later pass can rewrite an operand back into something legal-looking, and
 * rides the same switch as the other validation points: it proves nothing
 * about a program that never went through the allocator. */
static enum lco_status
lco_pass_ra_verify(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (ctx->options && !ctx->options->validate_ir)
      return LCO_SUCCESS;
   if (lco_ra_verify(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

static enum lco_status
lco_pass_ssa_elimination(struct lco_pass_ctx *ctx, char *error,
                         size_t error_size)
{
   if (lco_eliminate_ssa(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_UNENCODABLE,
                           LCO_ERROR_UNENCODABLE);
}

/* Plan section 2.8 step 17: ILP on the final code.  It runs before the late
 * placement so the waits the placement fixes up cover the schedule this pass
 * produced, not the one before it. */
static enum lco_status
lco_pass_schedule_post_ra(struct lco_pass_ctx *ctx, char *error,
                          size_t error_size)
{
   if (lco_schedule_post_ra(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_oom(ctx, "post-RA scheduling", error, error_size);
}

static enum lco_status
lco_pass_waitcnt_late(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_place_physical_waits(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR, LCO_ERROR_INVALID_IR);
}

/* Selection marks each source-level fence with a NOP that carries
 * is_memory_fence, so the wait placer knows where an ordering point is and
 * the hazard verifier knows where to look for the drain.  By the time the
 * machine pseudos are lowered both have run: the drain is an encoded CHECK in
 * front of the marker, and the marker itself is a word that encodes nothing.
 * Dropping it also matches the shape the ISA review recorded as the vendor's -
 * `check` immediately in front of the `barrier`, with no filler between.
 *
 * This is the last point where that is safe: waitcnt-late and verify-hazards
 * both read the flag, and everything after this pass only encodes. */
static void
lco_drop_fence_markers(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         if (!instr->is_memory_fence || instr->opcode != LCO_OPCODE_NOP)
            continue;
         lco_block_remove_instr_at(block, i);
         lco_free(instr);
      }
   }
}

static enum lco_status
lco_pass_lower(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   lco_drop_fence_markers(ctx->program);
   if (lco_lower_machine_pseudos(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_UNENCODABLE,
                           LCO_ERROR_UNENCODABLE);
}

static enum lco_status
lco_pass_post_ra(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* The copy cleanups are optimizations and the coalesce is not: a caller that
    * asked for the selected IR keeps its dead moves (the spill fixtures build
    * their pressure from the raw shape), but the branches and copies this pass
    * has always folded still are. */
   const bool optimize_copies = !ctx->options || !ctx->options->test_options || !ctx->options->test_options->disable_optimize;
   if (!lco_post_ra_simplify(ctx->program, optimize_copies, error, error_size))
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   /* No dead-code pass here: measured, it removes nothing.  After allocation
    * every definition is a fixed register, and the criterion's one protection
    * for those - "a definition that is not a temporary cannot be proven dead"
    * - keeps every instruction.  Removing dead code at this point needs the
    * register-level liveness lco_post_ra_liveness builds, which already backs
    * the dead-copy sweep inside lco_post_ra_simplify.  WP-13 measured 0
    * instructions across the corpus with the temp-indexed criterion here. */
   return LCO_SUCCESS;
}

static enum lco_status
lco_pass_layout(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* A branch may land on an empty predecessor of this block as well.
    * Give the prefix and its consumer a single-entry fall-through path. */
   for (size_t i = 1; i < ctx->program->block_count; i++) {
      struct lco_block *block = ctx->program->blocks[i];
      if (!block->instruction_count || block->instructions[0]->opcode != LCO_OPCODE_PREFIX_TP4)
         continue;
      struct lco_instr *nop = lco_instr_create(LCO_OPCODE_NOP);
      if (!nop || !lco_block_insert_instr_at(block, 0, nop)) {
         free(nop);
         return lco_pass_failure(ctx->program, LCO_FAILURE_OUT_OF_MEMORY, LCO_ERROR_OUT_OF_MEMORY);
      }
   }
   if (lco_layout_program(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_UNENCODABLE,
                           LCO_ERROR_UNENCODABLE);
}

/* The proof itself lives in lco_lane_coverage.c; this decides whether the
 * pipeline pays for it.  LCO_VALIDATE_LANES is off by default: the property is
 * a compile-time guarantee, so a build that does not check it produces the
 * same code, and the pass costs a bounded CFG search per gated use - 33.6 ms of
 * a 99 ms compile on the 1000-instruction mask corpus entry.  The suites that
 * assert the refusal set LCO_VALIDATE_LANES=1 through their own environment. */
static enum lco_status
lco_pass_verify_lane_coverage(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (!ctx->force_gated_pass && !lco_flag_bool(LCO_FLAG_VALIDATE_LANES))
      return LCO_SUCCESS;
   ctx->program->failure = lco_verify_lane_coverage(ctx->program, error, error_size);
   if (ctx->program->failure)
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR, LCO_ERROR_INVALID_IR);
   return LCO_SUCCESS;
}

/* The second placement, immediately before allocation.  Everything between the
 * two sites is a pass that removes instructions or rewrites operands; none of
 * them widens the set of lanes a gated instruction can enable, so re-proving
 * the property is a full secondary search for a result the first run already
 * established.  It stays available under LCO_VALIDATE_PASSES, which is the arm
 * that validates every boundary. */
static enum lco_status
lco_pass_verify_pre_ra_lanes(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (!ctx->force_gated_pass &&
       (!lco_flag_bool(LCO_FLAG_VALIDATE_LANES) ||
        !lco_flag_bool(LCO_FLAG_VALIDATE_PASSES)))
      return LCO_SUCCESS;
   return lco_pass_verify_lane_coverage(ctx, error, error_size);
}

static enum lco_status
lco_pass_prepare_phi_edges(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_prepare_phi_edges(ctx->program))
      return LCO_SUCCESS;
   if (error && error_size)
      snprintf(error, error_size, "phi edge preparation failed");
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

static enum lco_status
allocate_resources(struct lco_pass_ctx *ctx, bool allow_spill, char *error, size_t error_size)
{
   struct lco_program *program = ctx->program;
   enum lco_status status = lco_pass_place_gates(ctx, error, error_size);
   if (allow_spill && status == LCO_SUCCESS)
      status = lco_pass_lane_spill(ctx, error, error_size);
   if (allow_spill && status == LCO_SUCCESS) {
      lco_program_invalidate_live_ranges(program);
      status = lco_pass_ir_spill(ctx, error, error_size);
   }
   lco_program_invalidate_live_ranges(program);
   if (status == LCO_SUCCESS) {
      if (allow_spill)
         status = lco_pass_regalloc(ctx, error, error_size);
      else if (!lco_ra_place_prepared(ctx->program, &ctx->num_sgprs, &ctx->num_vgprs,
                                     error, error_size))
         status = lco_pass_failure(program, LCO_FAILURE_INVALID_IR, LCO_ERROR_INVALID_IR);
   }
   return status;
}

bool
lco_assign_gated_registers(struct lco_program *program,
                           unsigned *sgprs, unsigned *vgprs, char *error, size_t error_size)
{
   struct lco_pass_ctx ctx = { .program = program };
   if (allocate_resources(&ctx, false, error, error_size) != LCO_SUCCESS)
      return false;
   *sgprs = ctx.num_sgprs;
   *vgprs = ctx.num_vgprs;
   return true;
}

static enum lco_status
lco_pass_allocate_resources(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   return allocate_resources(ctx, true, error, error_size);
}

static enum lco_status
lco_pass_lower_phis(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_lower_physical_phis(ctx->program))
      return LCO_SUCCESS;
   if (error && error_size)
      snprintf(error, error_size, "physical phi lowering failed");
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR, LCO_ERROR_INVALID_IR);
}

static const struct lco_pass lco_program_passes[] = {
   { "verify-lane-coverage", lco_pass_verify_lane_coverage, LCO_COMPILE_STAGE_OPTIMIZE,
     false, false, NULL, .preserves_live_ranges = true },
   { "prepare-phi-edges", lco_pass_prepare_phi_edges, LCO_COMPILE_STAGE_OPTIMIZE, false, false, NULL },
   { "optimize", lco_pass_optimize, LCO_COMPILE_STAGE_OPTIMIZE, false, false,
     "pre-RA" },
   { "sink-loads", lco_pass_sink_loads, LCO_COMPILE_STAGE_SCHEDULE, false, false,
     NULL, .postcondition = lco_validate_check_domains },
   { "schedule", lco_pass_schedule, LCO_COMPILE_STAGE_SCHEDULE, false, false,
     NULL, .permutation = true },
   { "rematerialize", lco_pass_rematerialize, LCO_COMPILE_STAGE_RA, false,
     false, NULL },
   { "verify-pre-ra-lanes", lco_pass_verify_pre_ra_lanes, LCO_COMPILE_STAGE_RA,
     false, false, NULL, .preserves_live_ranges = true },
   /* LCO_DUMP_IR labels these two: before the allocator the operands are
    * temporaries, after it they are registers, and "which register did this
    * value get" is the question a placement defect asks.  Without the labels the
    * dump stops at pre-RA and the physical assignment is invisible (round 364
    * needed it to read the 24-site geometry emitter's position payload). */
   { "regalloc", lco_pass_allocate_resources, LCO_COMPILE_STAGE_RA, true, true,
     "post-RA", .postcondition = lco_validate_physical_operands },
   /* P1: the physical contract of what the allocator produced.  It reads and
    * reports, so it is not a print boundary and adds nothing to the dump. */
   { "ra-verify", lco_pass_ra_verify, LCO_COMPILE_STAGE_RA, false, true, NULL,
     .preserves_live_ranges = true },
   { "lower-phis", lco_pass_lower_phis, LCO_COMPILE_STAGE_LOWER, false, true,
     NULL, .postcondition = lco_validate_no_phis },
   { "ssa-elim", lco_pass_ssa_elimination, LCO_COMPILE_STAGE_LOWER, false, true,
     NULL, .postcondition = lco_validate_physical_operands },
   { "post-ra", lco_pass_post_ra, LCO_COMPILE_STAGE_LOWER, false, true,
     "post-RA-opt", .postcondition = lco_validate_physical_operands },
   { "schedule-post-ra", lco_pass_schedule_post_ra, LCO_COMPILE_STAGE_LOWER,
     false, true, NULL, .permutation = true },
   { "waitcnt-late", lco_pass_waitcnt_late, LCO_COMPILE_STAGE_LOWER, false,
     true, NULL, .postcondition = lco_validate_check_domains },


   { "verify-hazards", lco_pass_verify_hazards, LCO_COMPILE_STAGE_LOWER, false,
     true, NULL, .preserves_live_ranges = true },
   { "lower", lco_pass_lower, LCO_COMPILE_STAGE_LOWER, false, true, NULL, .postcondition = lco_validate_lowered_operands },
   { "layout", lco_pass_layout, LCO_COMPILE_STAGE_LOWER, false, true, NULL },
};

enum lco_status
lco_fail(struct lco_binary *out, enum lco_status status,
         enum lco_compile_stage stage, const char *message)
{
   out->status = status;
   out->completed_stage = stage;
   if (status != LCO_SUCCESS && out->failure == LCO_FAILURE_NONE)
      out->failure = lco_failure_reason_for_status(status);
   if (message != out->error)
      snprintf(out->error, sizeof(out->error), "%s", message);
   return status;
}

void
lco_binary_finish(struct lco_binary *binary)
{
   if (!binary)
      return;
   lco_free(binary->code);
   memset(binary, 0, sizeof(*binary));
}

static void
lco_program_size(const struct lco_program *program, size_t *blocks,
                 size_t *instructions, uint32_t *temps)
{
   size_t block_count = 0;
   size_t instruction_count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      if (!program->blocks[b])
         continue;
      ++block_count;
      instruction_count += program->blocks[b]->instruction_count;
   }
   *blocks = block_count;
   *instructions = instruction_count;
   *temps = program->next_temp;
}

/* Per-pass IR dumps are keyed by a dedicated variable: LCO_DUMP_IR already
 * means "dump the final IR and the code array" to the offline tool and to
 * lco_compile_options.dump_ir.  LCO_DUMP_PASS_IR carries a pass-name list (or
 * 1/all); LCO_DEBUG selects the channel by name, which turns on every pass
 * because only the dedicated variable can name one. */
static bool
lco_dump_pass(const char *name)
{
   const char *list = lco_flag_value(LCO_FLAG_DUMP_PASS_IR);
   if (list && *list) {
      if (!strcmp(list, "1") || !strcmp(list, "all"))
         return true;
      return strstr(list, name) != NULL;
   }
   return lco_debug_enabled(LCO_DEBUG_PASS_IR);
}

/* P1-4b: one JSON object per pass, appended as JSON Lines.  The file is
 * written only when LCO_PASS_JSON names a path; a failed open is a diagnostic
 * failure, never a compile failure (the compiler must produce the same binary
 * with or without the probe). */
static void
lco_pass_json_write(const char *path, const struct lco_pass *pass,
                    enum lco_status status, double ms, size_t blocks,
                    size_t instructions, uint32_t temps,
                    size_t blocks_before, size_t instructions_before,
                    uint32_t temps_before)
{
   FILE *file = fopen(path, "a");
   if (!file) {
      static _Thread_local bool warned;
      if (!warned) {
         warned = true;
         fprintf(stderr,
                 "lco: cannot append LCO_PASS_JSON '%s'; stats disabled\n",
                 path);
      }
      return;
   }
   fprintf(file,
           "{\"name\":\"%s\",\"stage\":%u,\"after_ra\":%s,"
           "\"status\":%d,\"ok\":%s,\"ms\":%.3f,"
           "\"blocks\":%zu,\"instructions\":%zu,\"temps\":%u,"
           "\"blocks_before\":%zu,\"instructions_before\":%zu,"
           "\"temps_before\":%u}\n",
           pass->name, (unsigned)pass->stage,
           pass->after_ra ? "true" : "false", (int)status,
           status == LCO_SUCCESS ? "true" : "false", ms, blocks, instructions,
           temps, blocks_before, instructions_before, temps_before);
   fclose(file);
}

static enum lco_status
lco_run_pass(struct lco_pass_ctx *ctx, const struct lco_pass *pass, char *error,
             size_t error_size)
{
   const bool timing = lco_debug_enabled(LCO_DEBUG_TIME);
   const bool stats = lco_debug_enabled(LCO_DEBUG_STATS);
   const char *json_path = lco_flag_value(LCO_FLAG_PASS_JSON);
   const bool json = json_path && *json_path;
   struct timespec before, after;
   if (timing || stats || json)
      clock_gettime(CLOCK_MONOTONIC, &before);
   /* P1-4 counters: the JSON record carries the IR size before and after the
    * pass, so a pass that does nothing (or grows the program) is visible. */
   size_t blocks_before = 0, instructions_before = 0;
   uint32_t temps_before = 0;
   if (json)
      lco_program_size(ctx->program, &blocks_before, &instructions_before,
                       &temps_before);

   /* The schedulers may reorder and nothing else.  Snapshot the per-block
    * instruction multiset first; comparing it after is the strongest statement
    * a reordering pass can make, and no per-opcode rule expresses it. */
   const bool permutation = pass->permutation;
   const uint64_t multiset_before =
      permutation ? lco_pass_instruction_multiset(ctx->program) : 0;
   /* Validate semantic dependency edges in addition to the cheap multiset
    * fingerprint when per-pass validation is enabled. */
   const bool check_dag =
      permutation && lco_flag_bool(LCO_FLAG_VALIDATE_PASSES);
   struct lco_dag_snapshot dag_before = {0};
   enum lco_status status;
   if (check_dag && !lco_dag_snapshot_program(ctx->program, &dag_before))
      status = lco_pass_oom(ctx, "dependency graph snapshot", error, error_size);
   else
      status = pass->run(ctx, error, error_size);
   struct lco_program *program = ctx->program;
   if (!pass->preserves_live_ranges)
      lco_program_invalidate_live_ranges(program);

   /* A refusal has to say something.  The passes mostly do, but a pass that
    * returns a status without a message leaves the driver (and this runner's
    * caller) with "compile failed" and nothing else - found by the pipeline
    * fuzz, whose whole contract is that every refusal is a clean, explained
    * outcome. */
   if (status != LCO_SUCCESS && error && error_size && !error[0])
      snprintf(error, error_size, "%s refused the program (status %d)",
               pass->name, (int)status);

   bool permutation_ok = true;
   if (status == LCO_SUCCESS && permutation &&
       lco_pass_instruction_multiset(program) != multiset_before) {
      snprintf(error, error_size,
               "%s added, dropped or rewrote an instruction", pass->name);
      permutation_ok = false;
   }
   if (status == LCO_SUCCESS && permutation_ok && check_dag) {
      char dag_error[192] = {0};
      if (!lco_dag_isomorphic(&dag_before, program, dag_error,
                              sizeof(dag_error))) {
         /* The matcher does not know which pass it is checking; the pass name
          * is what a reader needs to find the transform that broke the order. */
         snprintf(error, error_size, "%s %s", pass->name, dag_error);
         permutation_ok = false;
      }
   }
   if (check_dag)
      lco_dag_snapshot_finish(&dag_before);
   if (!permutation_ok) {
      ctx->out->failure = LCO_FAILURE_INVALID_IR;
      status = LCO_ERROR_INVALID_IR;
   }

   if (status == LCO_SUCCESS) {
      ctx->out->completed_stage = pass->stage;

      if (ctx->options && ctx->options->dump_ir && pass->dump_label) {
         fprintf(stderr, "--- %s ---\n", pass->dump_label);
         lco_print_program(program, stderr);
      }
      if (lco_dump_pass(pass->name)) {
         fprintf(stderr, "--- %s ---\n", pass->name);
         lco_print_program(program, stderr);
      }

      const bool validate = !ctx->options || ctx->options->validate_ir;
      /* Contract boundaries take the full validator. Assertion builds also
       * default to full validation at intermediate boundaries. The fast
       * override selects their structural check, unless full validation
       * was explicitly requested for every pass. */
      const char *validate_env = lco_flag_value(LCO_FLAG_VALIDATE_PASSES);
      const bool all_boundaries = lco_flag_bool(LCO_FLAG_VALIDATE_PASSES);
      const bool validate_each = validate_env ? all_boundaries
                                             : validate || ctx->validate_every_pass;
      const bool fast = lco_flag_value(LCO_FLAG_VALIDATE_FAST)
                           ? lco_flag_bool(LCO_FLAG_VALIDATE_FAST)
                           : !ctx->validate_every_pass;
      const bool full_requested = all_boundaries || lco_flag_bool(LCO_FLAG_VALIDATE_FULL);
      if ((pass->contract_validate && validate) || validate_each) {
         const bool fast_this = fast && !pass->contract_validate && !full_requested;
         if (program->stats) {
            if (fast_this)
               ++program->stats->fast_validations;
            else
               ++program->stats->full_validations;
         }
         bool resource_failure = false;
         /* The dominance check below needs the same graph.  Taking it from
          * the validator halves the two O(blocks^2) builds this boundary used
          * to make; the fast tier builds none, so the dominance check falls
          * back to its own. */
         struct lco_cfg shared_cfg = {0};
         bool valid =
            fast_this ? lco_validate_program_fast_classified(
                           program, pass->after_ra, &resource_failure, error,
                           error_size)
                      : lco_validate_program_classified_shared(
                           program, pass->after_ra, &resource_failure,
                           &shared_cfg, error, error_size);
         /* M4: the CFG-accurate statement of "every read sees a definition".
          *
          * WP-06: this runs by default now (lco_flags.c gives
          * LCO_VALIDATE_DOMINANCE the default "1").
          *
          * F2 review: a failure is a *default error*, at the same tier as every
          * other contract check in this loop.  It used to print a note and keep
          * going unless LCO_VALIDATE_FULL was set, which is how a read with no
          * definition at all - a hard, structural defect the validator already
          * reports as such - could be swallowed by the pipeline that was built
          * to catch it.
          *
          * The predication caveat is real but it belongs to the validator, not
          * here: this IR is predicated, so a read under an empty lane mask can
          * be legal without a dominating definition, and lco_dominance.c is what
          * knows whether a shape is that soft case.  It reports those itself
          * (note + true) and returns false only for the hard ones; classifying
          * by message text here would put the same rule in two places and get
          * it wrong in one of them. */
         bool dominance_failed = false;
         if (valid && lco_flag_bool(LCO_FLAG_VALIDATE_DOMINANCE)) {
            if (program->stats)
               ++program->stats->dominance_validations;
            char dominance_error[192];
            struct lco_cfg *cfg_arg = shared_cfg.block_count ? &shared_cfg : NULL;
            if (!lco_validate_dominance_with_cfg(program, cfg_arg,
                                                 &resource_failure,
                                                 dominance_error,
                                                 sizeof(dominance_error))) {
               snprintf(error, error_size, "%s", dominance_error);
               dominance_failed = true;
            }
         }
         if (valid && !dominance_failed && pass->postcondition) {
            const size_t failures = lco_alloc_failure_count();
            valid = pass->postcondition(program, error, error_size);
            resource_failure = lco_alloc_failure_count() != failures;
         }
         if (!valid || dominance_failed) {
            char detail[192];
            /* An allocation failure inside the validator is not invalid IR:
             * reporting it as such sends the driver looking for a compiler
             * bug instead of retrying with a smaller shader. */
            snprintf(detail, sizeof(detail),
                     resource_failure ? "%s ran out of memory validating: %s"
                                      : "%s left invalid IR: %s",
                     pass->name, error);
            snprintf(error, error_size, "%s", detail);
            ctx->out->failure = resource_failure ? LCO_FAILURE_OUT_OF_MEMORY
                                                 : LCO_FAILURE_INVALID_IR;
            status = resource_failure ? LCO_ERROR_OUT_OF_MEMORY
                                      : LCO_ERROR_INVALID_IR;
         }
         lco_cfg_finish(&shared_cfg);
      }
   }

   lco_stats_phase(program, pass->name, 0, pass->after_ra, status);

   /* The time covers the pass and the validation that follows it: per-pass
    * numbers are the basis for the Phase 0/Phase 1 comparison, and validation
    * is on by default in an assertion build. */
   if (timing || stats || json) {
      clock_gettime(CLOCK_MONOTONIC, &after);
      const double ms = (after.tv_sec - before.tv_sec) * 1000.0 +
                        (after.tv_nsec - before.tv_nsec) / 1e6;
      size_t blocks = 0, instructions = 0;
      uint32_t temps = 0;
      if (stats || json)
         lco_program_size(program, &blocks, &instructions, &temps);
      if (stats) {
         fprintf(stderr,
                 "lco: pass %-14s %6.2f ms  blocks=%zu instrs=%zu temps=%u\n",
                 pass->name, ms, blocks, instructions, temps);
      } else if (timing) {
         fprintf(stderr, "lco: pass %-14s %6.2f ms\n", pass->name, ms);
      }
      if (json)
         lco_pass_json_write(json_path, pass, status, ms, blocks, instructions,
                             temps, blocks_before, instructions_before,
                             temps_before);
   }

   if (status != LCO_SUCCESS) {
      /* Prefer the pass's own structured reason; otherwise map the status. */
      ctx->out->failure = program->failure != LCO_FAILURE_NONE
                             ? program->failure
                             : lco_failure_reason_for_status(status);
      ctx->out->ra_demand = program->ra.demand;
      if (ctx->options && ctx->options->dump_ir) {
         fprintf(stderr, "--- %s (failed) ---\n", pass->name);
         lco_print_program(program, stderr);
      }
      return status;
   }
   return LCO_SUCCESS;
}

bool
lco_pack_program(const struct lco_program *program, struct lco_binary *out,
                 bool dump_ir, char *error, size_t error_size)
{
   if (!program || !program->laid_out || !out)
      return lco_pack_error(error, error_size, "packing requires a completed layout");
   size_t count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (block->layout_start != count || block->instruction_count > program->layout_instructions - count)
         return lco_pack_error(error, error_size, "block sizes changed after layout");
      count += block->instruction_count;
   }
   if (count != program->layout_instructions || out->instruction_count != count ||
       out->code_size / (LCO_INSTRUCTION_DWORDS * sizeof(uint32_t)) < count ||
       (count && !out->code))
      return lco_pack_error(error, error_size, "output capacity and layout disagree");

   /* The last block has to end in a terminator: nothing follows it in the
    * layout, so a program that falls off the end keeps fetching.  This cannot
    * live in the structural validator - a pass boundary legitimately holds a
    * block that falls through into the next one, and unit fixtures exercise
    * partial programs - so it belongs here, at the one point that produces
    * bytes. */
   if (program->block_count) {
      const struct lco_block *last_block =
         program->blocks[program->block_count - 1];
      const struct lco_instr *last =
         last_block->instruction_count
            ? last_block->instructions[last_block->instruction_count - 1]
            : NULL;
      if (!last || last->opcode >= LCO_OPCODE_COUNT ||
          !lco_opcode_infos[last->opcode].is_terminator) {
         if (error && error_size)
            snprintf(error, error_size,
                     "the last block does not end in a terminator");
         if (dump_ir)
            lco_print_program(program, stderr);
         return false;
      }
   }
   const unsigned vgprs = lco_vgpr_limit(program);
   size_t offset = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lg200_instruction encoding;
         const struct lco_instr *instr = block->instructions[i];
         if ((unsigned)instr->opcode >= LCO_OPCODE_COUNT)
            return lco_pack_error(error, error_size, "unknown opcode while packing");
         const struct lco_branch_spec *branch = lco_branch_spec(lco_opcode_infos[instr->opcode].format);
         struct lco_instr resolved;
         if (branch) {
            resolved = *instr;
            if (!lco_resolve_branch(program, instr, branch, offset,
                                    &resolved.srcs[branch->target_src].value, error, error_size))
               return false;
            instr = &resolved;
         }
         if (!lco_pack_instruction_for_file(instr, vgprs, &encoding,
                                            error, error_size)) {
            if (dump_ir)
               lco_print_program(program, stderr);
            return false;
         }
         out->code[offset * LCO_INSTRUCTION_DWORDS] = encoding.inst_lo;
         out->code[offset * LCO_INSTRUCTION_DWORDS + 1] = encoding.inst_hi;
         ++offset;
      }
   }
   return true;
}

static enum lco_status
lco_compile_program_inner(struct lco_program *program,
                          const struct lco_compile_options *options,
                          struct lco_binary *out)
{
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   /* Diagnostic (LCO_DUMP_FLAGS=1): the codegen-affecting environment and its
    * fingerprint.  A bug report that includes this says which settings
    * produced the binary. */
   if (lco_debug_enabled(LCO_DEBUG_FLAGS))
      lco_flags_print(stderr);

   memset(out, 0, sizeof(*out));
   if (!program)
      return lco_fail(out, LCO_ERROR_INVALID_ARGUMENT,
                      LCO_COMPILE_STAGE_NONE, "program is NULL");
   if (options && !lco_target_request_supported(options->target))
      return lco_fail(out, LCO_ERROR_UNSUPPORTED, LCO_COMPILE_STAGE_NONE,
                      "unsupported LCO target, ISA schema or ABI version");
   if (!lco_program_start_attempt(program, out->error, sizeof(out->error)))
      return lco_fail(out, program->work->status, LCO_COMPILE_STAGE_NONE, out->error);
   const bool validate = !options || options->validate_ir;
   const bool time_stages = lco_debug_enabled(LCO_DEBUG_TIME);
   struct timespec ts_start, ts_now;
   if (time_stages)
      clock_gettime(CLOCK_MONOTONIC, &ts_start);
#define LCO_STAGE_TIME(name)                                                   \
   do {                                                                        \
      if (time_stages) {                                                       \
         clock_gettime(CLOCK_MONOTONIC, &ts_now);                              \
         fprintf(stderr, "lco: stage %-10s %6.1f ms\n", name,              \
                 (ts_now.tv_sec - ts_start.tv_sec) * 1000.0 +                  \
                    (ts_now.tv_nsec - ts_start.tv_nsec) / 1e6);                \
         ts_start = ts_now;                                                    \
      }                                                                        \
   } while (0)

   /* Selection pays the ABI entry mask debt itself (lco_select_program), so
    * this is the safety net for a program that arrives without it: the
    * validation below needs the capture to be defined, and a hand-built
    * program does not set the flag and still supplies its own setup. */
   if (!lco_emit_entry_setup(program, out->error, sizeof(out->error)))
      return lco_fail(out,
                      program->failure == LCO_FAILURE_OUT_OF_MEMORY
                         ? LCO_ERROR_OUT_OF_MEMORY
                         : LCO_ERROR_INVALID_IR,
                      LCO_COMPILE_STAGE_ISEL, out->error);
   if (!lco_validate_instruction_bounds(program, out->error, sizeof(out->error)))
      return lco_fail(out, LCO_ERROR_INVALID_IR, LCO_COMPILE_STAGE_VALIDATE, out->error);
   bool validate_resource_failure = false;
   if (validate &&
       !lco_validate_program_classified(program, false,
                                        &validate_resource_failure, out->error,
                                        sizeof(out->error))) {
      /* The pre-RA validation failure is the only place where the raw
       * post-isel program is still available; dump it on request so the
       * offending instruction can be read directly. */
      if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
         lco_print_program(program, stderr);
      return lco_fail(out,
                      validate_resource_failure ? LCO_ERROR_OUT_OF_MEMORY
                                                : LCO_ERROR_INVALID_IR,
                      LCO_COMPILE_STAGE_VALIDATE, out->error);
   }
   out->completed_stage = LCO_COMPILE_STAGE_VALIDATE;
   LCO_STAGE_TIME("validate");

   /* Diagnostic: the register allocator rejects a lane-mask use that precedes
    * its definition inside one block, but the ordinary validator tolerates it
    * (masks are de-SSA registers, so a loop-carried read legitimately precedes
    * the body's definition in layout order).  Inside the entry block there is
    * no such path, so report it here to see which pass produced it. */
   if (lco_flag_value(LCO_FLAG_CHECK_STAGES)) {
      /* One pass per block with a definition set: the report used to rescan
       * every earlier instruction for every lane-mask source (O(I^2)). */
      bool *mask_defined =
         program->next_temp
            ? calloc(program->next_temp, sizeof(*mask_defined))
            : NULL;
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *blk = program->blocks[b];
         if (mask_defined)
            memset(mask_defined, 0, program->next_temp * sizeof(*mask_defined));
         for (size_t i = 0; i < blk->instruction_count; ++i) {
            const struct lco_instr *ins = blk->instructions[i];
            for (unsigned s = 0; s < ins->num_srcs; ++s) {
               const struct lco_index src = ins->srcs[s];
               if (src.kind != LCO_INDEX_TEMP ||
                   src.reg_class != LCO_REG_LANE_MASK)
                  continue;
               const bool defined_earlier =
                  mask_defined && src.value < program->next_temp &&
                  mask_defined[src.value];
               if (!defined_earlier)
                  fprintf(stderr,
                          "lco: stage check: lane mask t%u used at bb%zu/%zu"
                          " (%s) before any definition in that block\n",
                          src.value, b, i,
                          lco_opcode_infos[ins->opcode].name);
            }
            /* A definition later in the same instruction does not define the
             * sources read by it (the hardware reads before it writes), so the
             * definitions are recorded after the source walk. */
            if (mask_defined) {
               for (unsigned d = 0; d < ins->num_defs; ++d) {
                  const struct lco_index def = ins->defs[d];
                  /* Any definition of the index counts, exactly as the
                   * rescan did; a temporary's definitions share one register
                   * class, which the validator enforces. */
                  if (def.kind == LCO_INDEX_TEMP &&
                      def.value < program->next_temp)
                     mask_defined[def.value] = true;
               }
            }
         }
      }
      free(mask_defined);
   }

   lco_stats_phase(program, "selected-ir", 0, false, LCO_SUCCESS);

   /* Dump selection before edge preparation splits the CFG. */
   if (lco_dump_pass("select")) {
      fprintf(stderr, "--- select ---\n");
      lco_print_program(program, stderr);
   }

   struct lco_pass_ctx ctx = {
      .program = program,
      .options = options,
      .out = out,
      .validate_every_pass = lco_validate_every_pass_default(),
   };
   for (size_t i = 0; i < sizeof(lco_program_passes) /
                              sizeof(lco_program_passes[0]);
        ++i) {
      const struct lco_pass *pass = &lco_program_passes[i];
      enum lco_status status = lco_check_work(program->work, false);
      if (status == LCO_SUCCESS)
         status = lco_run_pass(&ctx, pass, out->error, sizeof(out->error));
      if (program->work && program->work->status != LCO_SUCCESS) {
         status = program->work->status;
         out->failure = lco_failure_reason_for_status(status);
         out->ra_demand = (struct lco_ra_demand){0};
         snprintf(out->error, sizeof(out->error), "%s", lco_failure_reason_name(out->failure));
      }
      if (status != LCO_SUCCESS)
         return lco_fail(out, status, pass->stage, out->error);
   }

   out->info.num_sgprs = program->sgpr_count;
   out->info.num_vgprs = program->vgpr_count;
   lco_shader_info_from_program(&out->info, program);
   /* The driver binds one scratch allocation per invocation, so the reported
    * size has to fit it.  Both spill paths (pre-selection and the post-RA
    * retry) end up in nir->scratch_size, so checking the exported number
    * covers them without duplicating the accounting. */
   if (options && options->scratch_bytes_budget &&
       out->info.scratch_size > options->scratch_bytes_budget) {
      out->failure = LCO_FAILURE_SCRATCH_BUDGET;
      snprintf(out->error, sizeof(out->error),
               "scratch size %u exceeds the %u-byte budget",
               out->info.scratch_size, options->scratch_bytes_budget);
      return lco_fail(out, LCO_ERROR_UNSUPPORTED, LCO_COMPILE_STAGE_LOWER,
                      out->error);
   }
   out->completed_stage = LCO_COMPILE_STAGE_RA;

   out->completed_stage = LCO_COMPILE_STAGE_LOWER;

   size_t instruction_count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      if (program->blocks[b]->instruction_count >
          SIZE_MAX - instruction_count)
         return lco_fail(out, LCO_ERROR_OUT_OF_MEMORY,
                         LCO_COMPILE_STAGE_LOWER, "binary size overflow");
      instruction_count += program->blocks[b]->instruction_count;
   }

   if (instruction_count > UINT32_MAX /
                              (LCO_INSTRUCTION_DWORDS * sizeof(uint32_t)))
      return lco_fail(out, LCO_ERROR_OUT_OF_MEMORY, LCO_COMPILE_STAGE_LOWER,
                      "binary size overflow");
   /* Graphics embeds the code size in a 16-bit Shader Info field.  Compute
    * dispatches name the uploaded entry through MCS and carry no code length in
    * that record, so this graphics ABI limit does not apply to compute. */
   const size_t max_instructions =
      UINT16_MAX / (LCO_INSTRUCTION_DWORDS * sizeof(uint32_t));
   if (program->stage != MESA_SHADER_COMPUTE &&
       instruction_count > max_instructions) {
      out->failure = LCO_FAILURE_SHADER_CODE_SIZE;
      char message[192];
      snprintf(message, sizeof(message),
               "code size exceeds the 16-bit Shader Info field "
               "(%zu instructions, limit %zu, %zu bytes)",
               instruction_count, max_instructions,
               instruction_count * LCO_INSTRUCTION_DWORDS * sizeof(uint32_t));
      if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
         lco_print_program(program, stderr);
      return lco_fail(out, LCO_ERROR_UNENCODABLE, LCO_COMPILE_STAGE_LOWER,
                      message);
   }

   const size_t dword_count = instruction_count * LCO_INSTRUCTION_DWORDS;
   out->code = calloc(dword_count, sizeof(*out->code));
   if (dword_count && !out->code)
      return lco_fail(out, LCO_ERROR_OUT_OF_MEMORY, LCO_COMPILE_STAGE_LOWER,
                      "out of memory");
   out->instruction_count = instruction_count;
   out->code_size = dword_count * sizeof(*out->code);
   out->info.stage = program->stage;
   out->info.binary_size = out->code_size;
   /* LCO_COMPILE_STATS=1: the size every compile lands on.  The 16-bit Shader
    * Info field caps a kernel at 8191 instructions, and the subgroup broadcast
    * rows sit just over it (8579 for subgroupbroadcast_bvec3), so knowing the
    * size of the shapes that DO fit is what tells us whether the gap is a
    * fixed overhead or the per-element expansion. */
   if (lco_flag_value(LCO_FLAG_COMPILE_STATS))
      fprintf(stderr, "compile: stage=%d instructions=%zu bytes=%zu%c",
              (int)program->stage, instruction_count, out->code_size, 10);

   if (time_stages)
      clock_gettime(CLOCK_MONOTONIC, &ts_start);
   /* LCO_DUMP_PJ2: the selector each instruction carries into the encoder, in
    * emission order.  Dumped after every pass that can move or rewrite an
    * instruction, so the listing matches the words lco_pack_program writes. */
   if (lco_debug_enabled(LCO_DEBUG_PJ2))
      lco_dump_pj2(program, stderr);

   if (!lco_pack_program(program, out, options && options->dump_ir, out->error,
                         sizeof(out->error))) {
      free(out->code);
      out->code = NULL;
      out->code_size = 0;
      out->instruction_count = 0;
      out->info.binary_size = 0;
      out->failure = LCO_FAILURE_UNENCODABLE;
      return lco_fail(out, LCO_ERROR_UNENCODABLE, LCO_COMPILE_STAGE_PACK,
                      out->error);
   }
   if (program->stats && program->stats->collect_coverage && program->stats->stream)
      lco_stats_program(program->stats->stream, program, out);
   const bool trace_waits = lco_flag_value(LCO_FLAG_WAITCNT_STATS) != NULL;
   if (trace_waits || (program->stats && program->stats->stream)) {
      struct lco_packed_stats packed;
      lco_measure_packed_program(program, &packed);
      if (program->stats)
         program->stats->packed = packed;
      if (trace_waits) {
         fprintf(stderr, "pack: checks=%zu blocks=%zu\n", packed.checks,
                 program->block_count);
         if (packed.wait_gap_samples)
            fprintf(stderr, "wait-distance: avg=%.1f over %" PRIu64 " wait(s)\n",
                    (double)packed.wait_gap_instructions / packed.wait_gap_samples,
                    packed.wait_gap_samples);
      }
   }
   LCO_STAGE_TIME("pack");

   if (options && options->dump_ir)
      lco_print_program(program, stderr);
   if (options && (options->dump_ir || options->dump_asm)) {
      if (options->dump_asm)
         fprintf(stderr, "; %s (%zu instructions)\n",
                 mesa_shader_stage_name(program->stage), out->instruction_count);
      size_t pc = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i, ++pc) {
            const struct lg200_instruction word = {
               .inst_lo = out->code[pc * LCO_INSTRUCTION_DWORDS],
               .inst_hi = out->code[pc * LCO_INSTRUCTION_DWORDS + 1],
            };
            enum lco_opcode op = block->instructions[i]->opcode;
            if (!options->dump_asm || options->dump_ir)
               fprintf(stderr, "   asm[%zu] ", pc);
            lco_disasm_packed(op, &word, stderr);
            fputc('\n', stderr);
         }
      }
   }
   if (options && options->dump_ir) {
      for (size_t i = 0; i < out->instruction_count; ++i)
         fprintf(stderr, "   code[%zu] = %08x %08x\n", i,
                 out->code[i * LCO_INSTRUCTION_DWORDS],
                 out->code[i * LCO_INSTRUCTION_DWORDS + 1]);
   }

   out->status = LCO_SUCCESS;
   out->completed_stage = LCO_COMPILE_STAGE_PACK;
   out->error[0] = '\0';
   if (program->stats && program->stats->observe_packed)
      program->stats->observe_packed(program, program->stats->observer_data);
   return LCO_SUCCESS;
}

enum lco_status
lco_compile_program(struct lco_program *program,
                    const struct lco_compile_options *options,
                    struct lco_binary *out)
{
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   struct lco_work_budget work = {.options = options};
   struct lco_compile_stats *stats = options ? options->stats : NULL;
   struct lco_alloc_scope allocations;
   lco_stats_begin(stats, &allocations);
   const enum lco_status status = lco_compile_program_with_budget(program, options, &work, out);
   lco_stats_end(stats, &allocations, program ? (unsigned)program->stage : MESA_SHADER_NONE, out);
   return status;
}

enum lco_status
lco_compile_program_with_budget(struct lco_program *program,
                             const struct lco_compile_options *options,
                             struct lco_work_budget *work,
                             struct lco_binary *out)
{
   if (!out)
      return LCO_ERROR_INVALID_ARGUMENT;
   struct lco_flag_scope scope;
   if (!lco_flag_scope_begin(&scope)) {
      memset(out, 0, sizeof(*out));
      return lco_fail(out, LCO_ERROR_OUT_OF_MEMORY, LCO_COMPILE_STAGE_NONE,
                      "out of memory copying compiler options");
   }
   struct lco_compile_stats *previous = program ? program->stats : NULL;
   struct lco_work_budget *previous_work = program ? program->work : NULL;
   if (program) {
      program->work = work;
      program->stats = options ? options->stats : NULL;
   }
   if (program && program->stats)
      ++program->stats->machine_attempts;
   struct lco_attempt attempt = lco_attempt_begin(program);
   const enum lco_status status = lco_compile_program_inner(program, options, out);
   lco_attempt_end(program, attempt, "machine", false, status == LCO_SUCCESS,
                   out->failure);
   if (program) {
      program->stats = previous;
      program->work = previous_work;
   }
   lco_flag_scope_end(&scope);
   return status;
}

size_t
lco_pipeline_pass_count(void)
{
   return sizeof(lco_program_passes) / sizeof(lco_program_passes[0]);
}

const char *
lco_pipeline_pass_name(size_t index)
{
   if (index >= lco_pipeline_pass_count())
      return NULL;
   return lco_program_passes[index].name;
}

enum lco_status
lco_pipeline_run_pass(struct lco_program *program,
                      const struct lco_compile_options *options,
                      const char *name, char *error, size_t error_size)
{
   if (!program || !name) {
      if (error && error_size)
         snprintf(error, error_size, "invalid pipeline arguments");
      return LCO_ERROR_INVALID_ARGUMENT;
   }

   if (options && !lco_target_request_supported(options->target)) {
      if (error && error_size)
         snprintf(error, error_size, "unsupported LCO target, ISA schema or ABI version");
      return LCO_ERROR_UNSUPPORTED;
   }

   for (size_t i = 0; i < lco_pipeline_pass_count(); ++i) {
      const struct lco_pass *pass = &lco_program_passes[i];
      if (strcmp(pass->name, name))
         continue;
      struct lco_binary scratch = {0};
      if (!error || !error_size) {
         error = scratch.error;
         error_size = sizeof(scratch.error);
      }
      struct lco_flag_scope scope;
      if (!lco_flag_scope_begin(&scope)) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         snprintf(error, error_size, "out of memory copying compiler options");
         return LCO_ERROR_OUT_OF_MEMORY;
      }
      struct lco_pass_ctx ctx = {
         .program = program,
         .options = options,
         .out = &scratch,
         .force_gated_pass = true,
      };
      const enum lco_status status =
         lco_run_pass(&ctx, pass, error, error_size);
      if (status != LCO_SUCCESS)
         program->failure = scratch.failure;
      lco_flag_scope_end(&scope);
      return status;
   }

   if (error && error_size)
      snprintf(error, error_size, "no such LCO pass: %s", name);
   return LCO_ERROR_INVALID_ARGUMENT;
}
