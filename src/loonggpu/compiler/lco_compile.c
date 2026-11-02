/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_compiler.h"
#include "lco_debug.h"
#include "lco_disasm.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_post_ra.h"
#include "lco_schedule_post_ra.h"

#include <stdio.h>
#include <stdlib.h>
#include "util/macros.h"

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
   }
   return LCO_FAILURE_INVALID_IR;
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
   /* The program as it was before the IR spill rewrote it.  The spill is an
    * optimization: when its output cannot be allocated, this copy is compiled
    * instead of failing the shader.  Owned here and freed by the pipeline. */
   struct lco_program *pre_spill;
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
static enum lco_status
lco_pass_failure(struct lco_program *program, enum lco_failure_reason fallback,
                 enum lco_status status)
{
   if (program->failure == LCO_FAILURE_NONE)
      program->failure = fallback;
   switch (program->failure) {
   case LCO_FAILURE_OUT_OF_MEMORY:
      return LCO_ERROR_OUT_OF_MEMORY;
   case LCO_FAILURE_UNSUPPORTED:
      return LCO_ERROR_UNSUPPORTED;
   case LCO_FAILURE_UNENCODABLE:
      return LCO_ERROR_UNENCODABLE;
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
};

static enum lco_status
lco_pass_optimize(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* Keeps the IR as selected: the optimizer folds, CSEs and sinks almost any
    * cheaply constructed pressure, so a spill test needs the raw shape. */
   if (ctx->options && ctx->options->disable_optimize)
      return LCO_SUCCESS;
   const enum lco_status status = lco_optimize_program(ctx->program);
   if (status == LCO_SUCCESS)
      return status;
   if (error && error_size)
      snprintf(error, error_size,
               status == LCO_ERROR_OUT_OF_MEMORY
                  ? "the optimizer ran out of memory"
                  : "the optimizer left an invalid program");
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

static enum lco_status
lco_pass_mark_uniform(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_program_mark_uniform(ctx->program))
      return LCO_SUCCESS;
   return lco_pass_oom(ctx, "uniformity marking", error, error_size);
}

static enum lco_status
lco_pass_verify_hazards(struct lco_pass_ctx *ctx, char *error,
                        size_t error_size)
{
   if (lco_verify_hazard_waits(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}


static enum lco_status
lco_pass_insert_exec_mask(struct lco_pass_ctx *ctx, char *error,
                          size_t error_size)
{
   if (lco_insert_exec_mask(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

/* N12: the carry-gate fold.  It runs before allocation so the registers the
 * 0/1 carry and the two constant materialisations occupied go back into the
 * pool, and it is a no-op unless LCO_ADDC_GATE is set (the gate field is still
 * UNRESOLVED on silicon - see analysis/lco/p2-audit-m1-m7.md 8.12b). */
static enum lco_status
lco_pass_lower_carry_gate(struct lco_pass_ctx *ctx, char *error,
                          size_t error_size)
{
   (void)error;
   (void)error_size;
   lco_lower_carry_gate(ctx->program);
   return LCO_SUCCESS;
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

static enum lco_status
lco_pass_lane_spill(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_spill_lane_masks(ctx->program, error, error_size))
      return LCO_SUCCESS;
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

/* The spill is on by default: a shader that does not fit the register file is
 * rescued by parking a value in LDS instead of failing to compile.  Verified on
 * hardware with the pass forced on every shader (LCO_IR_SPILL_FORCE=2): the whole
 * compute.pipeline group goes from 166 failures to 164 (two cases rescued, none
 * broken).  LCO_RA_IR_SPILL=0 restores the old behaviour. */
static bool
lco_ir_spill_enabled(void)
{
   const char *value = getenv("LCO_RA_IR_SPILL");
   if (!value || !*value)
      return true;
   return strcmp(value, "0") != 0;
}

static enum lco_status
lco_pass_ir_spill(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* LCO_IR_SPILL_FORCE is the measurement knob that drives the spill on a
    * program the allocator can already handle; it implies the pass. */
   if (!lco_ir_spill_enabled() && !lco_flag_enabled(LCO_FLAG_IR_SPILL_FORCE))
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
   /* The LDS spill reserves headroom because a compute shader at 233..256 live
    * values is about to fail anyway (the reloads it adds need registers).  A
    * vertex shader's scratch budget is the whole file: without a staged window
    * it cannot be rescued at all, so the proactive pass may only take it when
    * it genuinely does not fit. */
   const unsigned spill_reserve =
      ctx->program->stage == MESA_SHADER_COMPUTE ? 24u : 0u;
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
   /* Keep the program the caller wrote: a spilled program that the allocator
    * rejects (measured: "source group is not aligned" on
    * workgroup_memory_explicit_layout.alias.*, where the allocator no longer
    * happened to place a b64 store's two sources as an aligned pair) must not
    * cost the shader its compilation. */
   if (!ctx->pre_spill) {
      ctx->pre_spill = calloc(1, sizeof(*ctx->pre_spill));
      if (ctx->pre_spill && !lco_program_clone(ctx->program, ctx->pre_spill)) {
         free(ctx->pre_spill);
         ctx->pre_spill = NULL;
      }
   }
   if (!lco_ir_spill_program(ctx->program, spill_reserve, local, UINT32_MAX,
                             UINT32_MAX, 0, scratch_offset, &changed, error,
                             error_size)) {
      /* The spill refuses before it rewrites anything, so this dump is the
       * program the allocator would have had to place. */
      if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
         lco_print_program(ctx->program, stderr);
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   }
   /* The spill inserts reloads and a wait after each of them, and it runs after
    * the "waitcnt" pass - so none of those checks ever reached the coalescer.
    * Whether the spill was the late source of checks was measurable:
    * subgroupbroadcast_bool ends up with 958 of them while lco_defer_checks
    * only ever saw 267, and every one of those 267 had a real producer behind
    * it.  Re-running the pass here puts the reload waits through the same
    * drain-and-drop rules as the selector's. */
   if (changed && !lco_defer_checks(ctx->program))
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   return LCO_SUCCESS;
}

static enum lco_status
lco_pass_regalloc(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* LCO_IR_SPILL_STATS: what the allocator receives and whether the retry
    * below is armed.  "ir-spill=0" means LCO_RA_IR_SPILL turned the pass off,
    * so a refusal is final for this program - that distinction used to be
    * invisible, and a leaked LCO_RA_IR_SPILL=0 in the unit-test process looked
    * exactly like a shader the spill could not rescue. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "regalloc: blocks=%zu temps=%u ir-spill=%d%c",
              ctx->program->block_count, ctx->program->next_temp,
              (int)lco_ir_spill_enabled(), 10);
   if (!lco_ir_spill_enabled()) {
      if (lco_assign_registers(ctx->program, &ctx->num_sgprs, &ctx->num_vgprs,
                               error, error_size))
         return LCO_SUCCESS;
      /* The spill rewrote this program; try the program as it was written
       * before giving the shader up. */
      if (ctx->pre_spill) {
         struct lco_program fallback = *ctx->pre_spill;
         free(ctx->pre_spill);
         ctx->pre_spill = NULL;
         if (lco_assign_registers(&fallback, &ctx->num_sgprs, &ctx->num_vgprs,
                                  error, error_size)) {
            struct lco_program old = *ctx->program;
            *ctx->program = fallback;
            lco_program_finish(&old);
            return LCO_SUCCESS;
         }
         lco_program_finish(&fallback);
      }
      return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                              LCO_ERROR_INVALID_IR);
   }
   /* P2-5.1: a failed allocation rewrites temporary indices in place before it
    * fails, so the retry needs the pre-allocation program.  Keep that copy,
    * then try the original first: spilling is the exception, and not replacing
    * the program on the common path preserves the caller's block and
    * instruction objects (the retry below does replace them). */
   struct lco_program pristine;
   if (!lco_program_clone(ctx->program, &pristine))
      return lco_pass_failure(ctx->program, LCO_FAILURE_OUT_OF_MEMORY,
                              LCO_ERROR_OUT_OF_MEMORY);
   if (lco_assign_registers(ctx->program, &ctx->num_sgprs, &ctx->num_vgprs,
                            error, error_size)) {
      lco_program_finish(&pristine);
      return LCO_SUCCESS;
   }
   struct lco_ra_demand demand = ctx->program->ra_demand;
   enum lco_failure_reason reason = ctx->program->failure;
   /* LCO_DUMP_IR_FAIL: the allocation refusal is a pass failure like any other,
    * and the program it refused is the only place where the values that did not
    * fit can be read.  (The register fields are the failed attempt's partial
    * assignment; the shape and the instructions are the pre-RA ones.) */
   if (lco_debug_enabled(LCO_DEBUG_IR_FAIL))
      lco_print_program(&pristine, stderr);
   /* LCO_IR_SPILL_STATS: the failure the retry is about to size itself from,
    * next to the spill model's own peak.  When the two disagree the retry is
    * spilling against the wrong number, and when "live" stays at the file size
    * the allocator is out of slots rather than out of headroom. */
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
         lco_live_ranges_finish(&ranges);
      }
      fprintf(stderr,
              "regalloc-fail: blocks=%zu instructions=%zu temps=%u "
              "demand valid=%d class=%d required=%u available=%u live=%u "
              "at=%u/%u model_peak=%u%c",
              ctx->program->block_count, instruction_count,
              ctx->program->next_temp, (int)demand.valid,
              (int)demand.reg_class, demand.required, demand.available,
              demand.live, demand.pressure_block, demand.pressure_instr,
              model_peak, 10);
   }
   /* Put the caller's program back to the pre-allocation IR: the failed
    * attempt already rewrote it, and the retry must start from the pristine
    * copy (spilling into the half-allocated program finds no temporaries left
    * and reports changed=0 - measured: ours_peak=49 against ra_live=253). */
   struct lco_program failed = *ctx->program;
   *ctx->program = pristine;
   lco_program_finish(&failed);
   /* The restored program carries no demand: keep the one the failed attempt
    * recorded, because the caller reports it (lco_binary.ra_demand). */
   ctx->program->ra_demand = demand;

   /* The spills accumulate: each attempt parks more values in LDS, starting
    * from the previous attempt's spilled program.  A failed allocation
    * rewrites its input, so the pre-allocation copy is taken before every
    * attempt and restored before the next spill. */
   struct lco_program work;
   if (!lco_program_clone(ctx->program, &work))
      return lco_pass_failure(ctx->program, LCO_FAILURE_OUT_OF_MEMORY,
                              LCO_ERROR_OUT_OF_MEMORY);
   /* Headroom the spill keeps for the address and reload temporaries it adds,
    * in slots: it is both what lco_ir_spill_program is told it may not use and
    * what the retry's target is measured against. */
   const unsigned spill_reserve = 8;
   /* The spill parks values in LDS, and the region is addressed by the
    * flattened invocation id and sized by the workgroup: a graphics stage has
    * no workgroup, so no retry can help it and the loop below never runs for
    * one.  The allocator's message cannot carry the explanation - its
    * buffer is already full with the numbers that matter - so the reason lives
    * in lco_spill.c next to the layout it comes from. */
   const uint32_t scratch_offset =
      ctx->options && ctx->options->abi.graphics_scratch_staged
         ? LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET
         : 0;
   const bool vertex_scratch =
      ctx->program->stage == MESA_SHADER_VERTEX && scratch_offset != 0;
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
   for (unsigned attempt = 0; attempt < 8 && spill_possible; ++attempt) {
      if (!demand.valid || demand.reg_class != LCO_REG_VGPR)
         break;
      const unsigned deficit = demand.required > demand.available
                                  ? demand.required - demand.available
                                  : 1u;
      const uint32_t at_block = demand.pressure_block;
      const uint32_t at_instr = demand.pressure_instr;
      const unsigned local = lco_compile_local_total(&work);
      char spill_error[192] = {0};
      bool changed = false;
      work.ra_demand.valid = false;
      const unsigned target = 256 - spill_reserve;
      /* Size the relief from what the allocator reports: it knows how many
       * slots are in use at the failure, so free at least that many beyond
       * what the file offers, plus a little headroom for the spill's own
       * address and reload temporaries.  A convex-path failure reports the
       * failed interval's size and the free slots instead of a live count
       * (live stays zero), so fall back to the spill model's own peak: it is
       * the only measurement of the pressure in that case, and without it the
       * retry spilled one value per attempt and never converged. */
      unsigned peak_before = 0;
      if (!demand.live) {
         struct lco_live_ranges rb = {0};
         if (lco_live_ranges_build(&work, &rb)) {
            (void)lco_ir_spill_pressure(&work, &rb, &peak_before, NULL, NULL);
            lco_live_ranges_finish(&rb);
         }
      }
      const unsigned want =
         demand.live
            ? (demand.live + 4 > target ? demand.live + 4 - target : 1u)
            : (peak_before > target ? peak_before - target + 4 : 1u);
      const bool spill_ok =
         lco_ir_spill_program(&work, spill_reserve, local, UINT32_MAX,
                              UINT32_MAX, want, scratch_offset, &changed,
                              spill_error, sizeof(spill_error));
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
         unsigned ours = 0;
         uint32_t pb = 0, pi = 0;
         struct lco_live_ranges r = {0};
         if (lco_live_ranges_build(&work, &r)) {
            (void)lco_ir_spill_pressure(&work, &r, &ours, &pb, &pi);
            lco_live_ranges_finish(&r);
         }
         fprintf(stderr,
                 "retry[%u]: deficit=%u at=%u/%u req=%u avail=%u ra_live=%u "
                 "ours_peak=%u shared=%u "
                 "ok=%d changed=%d err='%s'\n",
                 attempt, deficit, at_block, at_instr, demand.required,
                 demand.available, demand.live, ours, work.shared_size,
                 (int)spill_ok, (int)changed, spill_error);
      }
      if (!spill_ok || !changed)
         break;
      struct lco_program pre_ra;
      if (!lco_program_clone(&work, &pre_ra))
         break;
      if (lco_assign_registers(&work, &ctx->num_sgprs, &ctx->num_vgprs, error,
                               error_size)) {
         struct lco_program old = *ctx->program;
         *ctx->program = work;
         lco_program_finish(&old);
         lco_program_finish(&pre_ra);
         return LCO_SUCCESS;
      }
      demand = work.ra_demand;
      reason = work.failure;
      lco_program_finish(&work);
      work = pre_ra;
   }
   lco_program_finish(&work);
   /* Report what the allocator actually hit: the retry must not turn an
    * exhausted register file into "invalid IR", which would send the caller
    * looking for a bug in the shader instead of at the pressure. */
   ctx->program->failure = reason;
   ctx->program->ra_demand = demand;
   return lco_pass_failure(ctx->program, reason, LCO_ERROR_INVALID_IR);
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

static enum lco_status
lco_pass_waitcnt(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   /* P1-WAIT-01/02: the deferred placement is the default; LCO_LEGACY_CHECKS
    * restores the full-domain check after every memory operation for A/B. */
   if (lco_flag_value(LCO_FLAG_LEGACY_CHECKS))
      return LCO_SUCCESS;
   if (lco_defer_checks(ctx->program))
      return LCO_SUCCESS;
   return lco_pass_oom(ctx, "check placement", error, error_size);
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

/* The same placement on the final code (plan section 2.8 step 16).  It is a
 * repair pass, not a second opinion: it inserts the drains the allocator's
 * register reuse needs, moves waits down to their readers, and narrows what it
 * finds - but it does not delete.  The early invocation is where deletion is
 * justified, because it sees the whole program with each value in its own
 * temporary; after allocation a register carries several unrelated values over
 * time, and "a later wait covers this one" is much harder to argue. */
static enum lco_status
lco_pass_waitcnt_late(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_flag_value(LCO_FLAG_LEGACY_CHECKS))
      return LCO_SUCCESS;
   if (lco_defer_checks_repair(ctx->program))
      return LCO_SUCCESS;
   return lco_pass_oom(ctx, "check placement", error, error_size);
}

static enum lco_status
lco_pass_lower(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_lower_program(ctx->program, error, error_size))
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
   const bool optimize_copies = !ctx->options || !ctx->options->disable_optimize;
   if (lco_post_ra_simplify(ctx->program, optimize_copies, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

static enum lco_status
lco_pass_layout(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_layout_program(ctx->program, error, error_size))
      return LCO_SUCCESS;
   return lco_pass_failure(ctx->program, LCO_FAILURE_UNENCODABLE,
                           LCO_ERROR_UNENCODABLE);
}

/* M4: phis exist only between selection and this pass.  It runs before the
 * optimizer, which may not see one. */
static enum lco_status
lco_pass_lower_phis(struct lco_pass_ctx *ctx, char *error, size_t error_size)
{
   if (lco_lower_phis_program(ctx->program))
      return LCO_SUCCESS;
   if (error && error_size)
      snprintf(error, error_size, "phi lowering failed");
   return lco_pass_failure(ctx->program, LCO_FAILURE_INVALID_IR,
                           LCO_ERROR_INVALID_IR);
}

/* Passes allowed to reorder instructions but not to add, drop or rewrite one.
 * The runner snapshots the per-block instruction multiset around them, which no
 * per-opcode contract can express: "the same instructions, in another order". */
static const char *const lco_permutation_passes[] = {
   "schedule",
   "schedule-post-ra",
};

static bool
lco_pass_is_permutation(const char *name)
{
   for (size_t i = 0; i < ARRAY_SIZE(lco_permutation_passes); ++i)
      if (!strcmp(lco_permutation_passes[i], name))
         return true;
   return false;
}

static const struct lco_pass lco_program_passes[] = {
   { "lower-phis", lco_pass_lower_phis, LCO_COMPILE_STAGE_OPTIMIZE, false,
     false, NULL },
   { "optimize", lco_pass_optimize, LCO_COMPILE_STAGE_OPTIMIZE, false, false,
     "pre-RA" },
   { "mark-uniform", lco_pass_mark_uniform, LCO_COMPILE_STAGE_OPTIMIZE, false,
     false, NULL },
   { "exec-mask", lco_pass_insert_exec_mask, LCO_COMPILE_STAGE_OPTIMIZE,
     false, false, NULL },
   { "carry-gate", lco_pass_lower_carry_gate, LCO_COMPILE_STAGE_OPTIMIZE,
     false, false, NULL },
   /* First placement, before allocation: the allocator sees settled waits. */
   { "waitcnt", lco_pass_waitcnt, LCO_COMPILE_STAGE_OPTIMIZE, false, false,
     NULL },



   { "schedule", lco_pass_schedule, LCO_COMPILE_STAGE_SCHEDULE, false, false,
     NULL },
   { "rematerialize", lco_pass_rematerialize, LCO_COMPILE_STAGE_RA, false,
     false, NULL },
   { "lane-spill", lco_pass_lane_spill, LCO_COMPILE_STAGE_RA, false, false,
     NULL },
   /* P2-5①: the LDS spill runs before allocation when LCO_RA_IR_SPILL is set
    * (and unconditionally when LCO_IR_SPILL_FORCE asks for it, so the hardware
    * runs can exercise the path on shaders that fit the file).  Without the
    * environment it returns immediately, and it is a no-op when the program
    * does not need spilling. */
   { "ir-spill", lco_pass_ir_spill, LCO_COMPILE_STAGE_RA, false, false, NULL },
   /* LCO_DUMP_IR labels these two: before the allocator the operands are
    * temporaries, after it they are registers, and "which register did this
    * value get" is the question a placement defect asks.  Without the labels the
    * dump stops at pre-RA and the physical assignment is invisible (round 364
    * needed it to read the 24-site geometry emitter's position payload). */
   { "regalloc", lco_pass_regalloc, LCO_COMPILE_STAGE_RA, true, true,
     "post-RA" },
   { "ssa-elim", lco_pass_ssa_elimination, LCO_COMPILE_STAGE_LOWER, false, true,
     NULL },
   { "post-ra", lco_pass_post_ra, LCO_COMPILE_STAGE_LOWER, false, true,
     "post-RA-opt" },
   /* Plan section 2.8 step 16: the placement runs a second time here, on the
    * final code.  The early invocation stays because the allocator's choice
    * depends on the waits it sees - moving the pass outright cost the corpus
    * mesh case "displace" 9.9% (1.418 ms against 1.290, three runs each,
    * gate protocol) - while only this position can see the register reuse the
    * allocator created and drain two memory operations writing one register
    * (lco_insert_alias_drains). */
   { "schedule-post-ra", lco_pass_schedule_post_ra, LCO_COMPILE_STAGE_LOWER,
     false, true, NULL },
   { "waitcnt-late", lco_pass_waitcnt_late, LCO_COMPILE_STAGE_LOWER, false,
     true, NULL },


   /* Plan section 2.8 step 18: the hazard verifier runs last, not in the
    * middle of the optimize stage.  It used to sit right after waitcnt, so
    * every pass that runs later - scheduling, rematerialisation, the IR
    * spill, allocation, the post-RA optimiser - could leave a check behind a
    * reader without any verifier seeing it.  The spill's missing store drain
    * (perf/run_gl.py --spill-check) was exactly such a case: the pass that
    * introduced it ran after the verifier.  Placement: after post-RA and
    * before lower, i.e. as late as the IR still carries temporaries and
    * CHECK opcodes. */
   { "verify-hazards", lco_pass_verify_hazards, LCO_COMPILE_STAGE_LOWER, false,
     true, NULL },
   { "lower", lco_pass_lower, LCO_COMPILE_STAGE_LOWER, false, true, NULL },
   { "layout", lco_pass_layout, LCO_COMPILE_STAGE_LOWER, false, true, NULL },
};

static enum lco_status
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
   free(binary->code);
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
      static bool warned;
      if (!warned) {
         warned = true;
         fprintf(stderr,
                 "loongvk: cannot append LCO_PASS_JSON '%s'; stats disabled\n",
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
   const bool permutation = lco_pass_is_permutation(pass->name);
   const uint64_t multiset_before =
      permutation ? lco_pass_instruction_multiset(ctx->program) : 0;

   enum lco_status status = pass->run(ctx, error, error_size);
   struct lco_program *program = ctx->program;

   /* A refusal has to say something.  The passes mostly do, but a pass that
    * returns a status without a message leaves the driver (and this runner's
    * caller) with "compile failed" and nothing else - found by the pipeline
    * fuzz, whose whole contract is that every refusal is a clean, explained
    * outcome. */
   if (status != LCO_SUCCESS && error_size && (!error || error[0] == '\0'))
      snprintf(error, error_size, "%s refused the program (status %d)",
               pass->name, (int)status);

   if (status == LCO_SUCCESS && permutation &&
       lco_pass_instruction_multiset(program) != multiset_before) {
      snprintf(error, error_size,
               "%s added, dropped or rewrote an instruction", pass->name);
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
      /* P1-ROB-06: the full pipeline validates every boundary by default in an
       * assertion build; the single-pass harness leaves it to the flag.  An
       * explicit LCO_VALIDATE_PASSES=0 turns it off, =1 forces it on. */
      const char *validate_env = lco_flag_value(LCO_FLAG_VALIDATE_PASSES);
      bool validate_each = ctx->validate_every_pass || validate_env != NULL;
      if (validate_env && strtoul(validate_env, NULL, 10) == 0)
         validate_each = false;
      if ((pass->contract_validate && validate) || validate_each) {
         /* P1-4: opt-in structural tier for pass boundaries.  It used to
          * require options->validate_ir to be off, so the offline compiler
          * (which always validates) could never exercise it; the tier is
          * independent of that option now.  Contract points stay full, and
          * LCO_VALIDATE_FULL=1 forces the full tier everywhere (debugging the
          * validator itself). */
         const bool fast_boundaries =
            lco_flag_value(LCO_FLAG_VALIDATE_FAST) != NULL &&
            lco_flag_value(LCO_FLAG_VALIDATE_FULL) == NULL;
         const bool fast_this = fast_boundaries && validate_each &&
                                !pass->contract_validate;
         if (fast_this)
            fprintf(stderr, "loongvk: fast validation after %s\n",
                    pass->name);
         bool resource_failure = false;
         const bool valid =
            fast_this ? lco_validate_program_fast_classified(
                           program, pass->after_ra, &resource_failure, error,
                           error_size)
                      : lco_validate_program_classified(
                           program, pass->after_ra, &resource_failure, error,
                           error_size);
         /* M4: the CFG-accurate statement of "every read sees a definition".
          * It is a diagnostic rather than a contract because this IR is
          * *predicated*: a read under an empty lane mask observes nothing, so a
          * value defined only in the region that set the mask is legal without
          * dominating the read.  Dominance in the unpredicated sense is what
          * M5's exec domains will make precise; until then the check names
          * the sites so the model can be built from them instead of guessed. */
         if (valid && lco_flag_value(LCO_FLAG_VALIDATE_DOMINANCE)) {
            char dominance_error[192];
            if (!lco_validate_dominance(program, dominance_error,
                                        sizeof(dominance_error)))
               fprintf(stderr, "loongvk: dominance note after %s: %s\n",
                       pass->name, dominance_error);
         }
         if (!valid) {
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
         } else {
            /* The pass did its job, not just "found legal IR": plan section
             * 2.10 item 2 asks every pass to state its guarantee, and this is
             * where it is checked.  A violated postcondition is a compiler
             * bug, so it is reported like invalid IR (the driver retries with
             * a smaller shader if it can). */
            char contract_error[192];
            if (!lco_pass_postcondition(pass->name, program, contract_error,
                                        sizeof(contract_error))) {
               snprintf(error, error_size, "%s left invalid IR: %s",
                        pass->name, contract_error);
               ctx->out->failure = LCO_FAILURE_INVALID_IR;
               status = LCO_ERROR_INVALID_IR;
            }
         }
      }
   }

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
                 "loongvk: pass %-14s %6.2f ms  blocks=%zu instrs=%zu temps=%u\n",
                 pass->name, ms, blocks, instructions, temps);
      } else if (timing) {
         fprintf(stderr, "loongvk: pass %-14s %6.2f ms\n", pass->name, ms);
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
      ctx->out->ra_demand = program->ra_demand;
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
   size_t offset = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lg200_instruction encoding;
         if (!lco_pack_instruction(block->instructions[i], &encoding, error,
                                   error_size)) {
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

enum lco_status
lco_compile_program(struct lco_program *program,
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
   const bool validate = !options || options->validate_ir;
   const bool time_stages = lco_debug_enabled(LCO_DEBUG_TIME);
   struct timespec ts_start, ts_now;
   if (time_stages)
      clock_gettime(CLOCK_MONOTONIC, &ts_start);
#define LCO_STAGE_TIME(name)                                                   \
   do {                                                                        \
      if (time_stages) {                                                       \
         clock_gettime(CLOCK_MONOTONIC, &ts_now);                              \
         fprintf(stderr, "loongvk: stage %-10s %6.1f ms\n", name,              \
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
                          "loongvk: stage check: lane mask t%u used at bb%zu/%zu"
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

   /* Pre-pipeline dump: the IR the selector produced, before the first pass
    * runs.  It exists because lower-phis is the first pass, so a phi is only
    * visible here - LCO_DUMP_PASS_IR=<name> dumps *after* a pass and the
    * M4 acceptance ("the five join/loop/break/discard shapes show a phi")
    * had nothing to read.  "select" names the pipeline step the plan calls
    * step 2, and no pass has that name, so the list cannot match one. */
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
      const enum lco_status status =
         lco_run_pass(&ctx, pass, out->error, sizeof(out->error));
      if (status != LCO_SUCCESS) {
         if (ctx.pre_spill) {
            lco_program_finish(ctx.pre_spill);
            free(ctx.pre_spill);
            ctx.pre_spill = NULL;
         }
         return lco_fail(out, status, pass->stage, out->error);
      }
   }
   if (ctx.pre_spill) {
      lco_program_finish(ctx.pre_spill);
      free(ctx.pre_spill);
      ctx.pre_spill = NULL;
   }

   unsigned num_sgprs = ctx.num_sgprs;
   unsigned num_vgprs = ctx.num_vgprs;
   if (num_sgprs > UINT16_MAX || num_vgprs > UINT16_MAX)
      return lco_fail(out, LCO_ERROR_UNENCODABLE, LCO_COMPILE_STAGE_RA,
                      "register count overflow");
   out->info.num_sgprs = num_sgprs;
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

   /* Post-RA parallel-copy lowering may claim one scratch VGPR beyond the
    * register allocator's high-water mark. */
   if (program->parallel_copy_scratch_used) {
      if (num_vgprs >= UINT8_MAX)
         return lco_fail(out, LCO_ERROR_UNENCODABLE, LCO_COMPILE_STAGE_LOWER,
                         "parallel copy scratch register overflow");
      ++num_vgprs;
   }
   out->info.num_vgprs = num_vgprs;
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
   /* The packed Shader Info record carries the code size in 16 bits of bytes
    * (the observed 0x1410 field for a 5136-byte shader).  Reject an oversized
    * binary here, where the compile status can still say UNENCODABLE, instead
    * of letting the ABI builder refuse the draw later. */
   const size_t max_instructions =
      UINT16_MAX / (LCO_INSTRUCTION_DWORDS * sizeof(uint32_t));
   if (instruction_count > max_instructions) {
      char message[192];
      snprintf(message, sizeof(message),
               "code size exceeds the 16-bit Shader Info field "
               "(%zu instructions, limit %zu, %zu bytes)",
               instruction_count, max_instructions,
               instruction_count * LCO_INSTRUCTION_DWORDS * sizeof(uint32_t));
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
   if (lco_flag_value(LCO_FLAG_WAITCNT_STATS)) {
      unsigned checks = 0;
      for (size_t b = 0; b < program->block_count; ++b)
         for (size_t i = 0; i < program->blocks[b]->instruction_count; ++i)
            if (program->blocks[b]->instructions[i]->opcode == LCO_OPCODE_CHECK)
               ++checks;
      fprintf(stderr, "pack: checks=%u blocks=%zu%c", checks,
              program->block_count, 10);
   }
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
   LCO_STAGE_TIME("pack");

   if (options && options->dump_ir) {
      lco_print_program(program, stderr);
      for (size_t i = 0; i < out->instruction_count; ++i) {
         const struct lg200_instruction instruction = {
            .inst_lo = out->code[i * LCO_INSTRUCTION_DWORDS],
            .inst_hi = out->code[i * LCO_INSTRUCTION_DWORDS + 1],
         };
         fprintf(stderr, "   asm[%zu] ", i);
         lco_disasm_instruction(&instruction, stderr);
         fputc('\n', stderr);
      }
      for (size_t i = 0; i < out->instruction_count; ++i)
         fprintf(stderr, "   code[%zu] = %08x %08x\n", i,
                 out->code[i * LCO_INSTRUCTION_DWORDS],
                 out->code[i * LCO_INSTRUCTION_DWORDS + 1]);
   }

   out->status = LCO_SUCCESS;
   out->completed_stage = LCO_COMPILE_STAGE_PACK;
   out->error[0] = '\0';
   return LCO_SUCCESS;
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

   for (size_t i = 0; i < lco_pipeline_pass_count(); ++i) {
      if (strcmp(lco_program_passes[i].name, name))
         continue;
      struct lco_binary scratch = {0};
      struct lco_pass_ctx ctx = {
         .program = program,
         .options = options,
         .out = &scratch,
      };
      return lco_run_pass(&ctx, &lco_program_passes[i], error, error_size);
   }

   if (error && error_size)
      snprintf(error, error_size, "no such LCO pass: %s", name);
   return LCO_ERROR_INVALID_ARGUMENT;
}
