/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Memory access selection tests. */

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_wait_before_workgroup_barrier(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index address = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index descriptor = lco_fixed(LCO_REG_SGPR, 12);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 1);
   expect(lco_build_load_v_buff_b32(&b, value, address, descriptor,
                                    lco_constant(0)) &&
          lco_build_check(&b) &&
          lco_build_barrier(&b) &&
          lco_build_check(&b) &&
          lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 2), value) &&
          lco_build_exit(&b), "build a load consumed after a rendezvous");

   expect(lco_place_physical_waits(&program, NULL, 0),
          "place waits around the workgroup barrier");
   expect(block->instruction_count >= 3 &&
          block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
          block->instructions[2]->opcode == LCO_OPCODE_BARRIER,
          "the load drains before the rendezvous");
   lco_program_finish(&program);
}

void
test_acquire_between_loads(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index zero = lco_constant(0);
   const struct lco_index lo = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index hi = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index data = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index guard = lco_fixed(LCO_REG_VGPR, 3);

   struct lco_instr *first = lco_build_load_v_flat_b32(&b, guard, lo, hi, zero, zero);
   struct lco_instr *acquire = lco_build_nop(&b);
   expect(first && acquire, "load guard and emit the source fence marker");
   acquire->is_memory_fence = true;
   struct lco_instr *second = lco_build_load_v_flat_b32(&b, data, lo, hi, zero, zero);
   expect(second && lco_build_check(&b) && lco_build_exit(&b), "load payload");
   char error[128] = {0};
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)) &&
          strstr(error, "memory fence"), "reject a fence with an outstanding load");
   expect(lco_place_physical_waits(&program, error, sizeof(error)) &&
          lco_verify_hazard_waits(&program, error, sizeof(error)), error);
   expect(block->instruction_count == 6 && block->instructions[0] == first &&
          block->instructions[1]->opcode == LCO_OPCODE_CHECK &&
          block->instructions[1]->check_domain == 2 &&
          block->instructions[2] == acquire && block->instructions[3] == second,
          "drain vector memory at the acquire between independent loads");
   lco_program_finish(&program);
}

/* The returned old value and a later read of the updated word are
 * independent consumers. A register-only scoreboard misses the second. */
void
test_atomic_wait_consumers(void)
{
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index hi = lco_fixed(LCO_REG_VGPR, 1);
   const struct lco_index data = lco_fixed(LCO_REG_VGPR, 2);
   const struct lco_index sink = lco_fixed(LCO_REG_VGPR, 3);
   const struct lco_index zero = lco_constant(0);
   const struct lco_index desc[] = {lco_fixed(LCO_REG_SGPR, 12), lco_fixed(LCO_REG_SGPR, 13),
                                    lco_fixed(LCO_REG_SGPR, 14), lco_fixed(LCO_REG_SGPR, 15)};
   const struct lco_index offset = lco_fixed(LCO_REG_SGPR, 6);
   enum { FLAT, SHARED, BUFFER };
   enum { SAME_WORD, OLD_VALUE, OTHER_SPACE };
   char error[160];
   for (unsigned space = FLAT; space <= BUFFER; ++space) {
      const uint8_t required = space == SHARED ? 8 : 2;
      for (unsigned consumer = SAME_WORD; consumer <= OTHER_SPACE; ++consumer) {
         for (unsigned split = 0; split <= 1; ++split) {
            struct lco_program program;
            lco_program_init(&program, MESA_SHADER_COMPUTE);
            struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
            if (space == SHARED)
               expect(lco_build_atomic_sm_add_u32(&b, data, data, addr), "issue a shared atomic");
            else if (space == BUFFER)
               expect(lco_build_s_mov_b32(&b, offset, zero) &&
                      lco_build_v_mov_b32(&b, addr, offset) &&
                      lco_build_atomic_v_buff_add_i32(&b, data, data, desc[0], desc[1],
                                                      desc[2], desc[3], offset, zero),
                      "update buffer descriptor 12 at byte zero");
            else
               expect(lco_build_atomic_v_flat_add_i32(&b, data, data, addr, hi, zero, zero),
                      "issue a flat atomic");
            if (split)
               b = lco_builder_init(&program, lco_program_create_block(&program));

            struct lco_instr *wait = lco_build_check(&b);
            if (consumer == OLD_VALUE)
               expect(lco_build_v_mov_b32(&b, sink, data), "consume the returned value");
            else if (consumer == SAME_WORD && space == BUFFER)
               expect(lco_build_load_v_buff_b32(&b, sink, addr, desc[0], zero),
                      "reload the same buffer word after dropping the atomic result");
            else if ((consumer == SAME_WORD) == (space == SHARED))
               expect(lco_build_load_sm_b32(&b, sink, addr), "read shared memory");
            else
               expect(lco_build_load_v_flat_b32(&b, sink, addr, hi, zero, zero), "read flat memory");
            expect(wait && lco_build_check(&b) && lco_build_exit(&b), "finish the atomic program");

            wait->check_domain = 4;
            bool ready = lco_verify_hazard_waits(&program, error, sizeof(error));
            expect(ready == (space == BUFFER && consumer == OTHER_SPACE), "ordinary VS cannot drain an atomic");
            if (!ready) {
               expect(strstr(error, consumer == OLD_VALUE ? "reads v2" : "memory write"),
                      "identify the undrained register or memory effect");
            }
            wait->check_domain = required;
            expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
            if (consumer == SAME_WORD) {
               /* Remove the actual wait, then let late placement repair the
                * missing ordering even if the producer is in a predecessor. */
               wait->opcode = LCO_OPCODE_NOP;
               expect(lco_place_physical_waits(&program, error, sizeof(error)), "repair missing atomic wait");
               expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
            }
            lco_program_finish(&program);
         }
      }
   }
}

/* The store is issued with p0. Clearing p1 and using it as the next
 * iteration's load gate leaves the prior LDS write pending. */
void
test_physical_loop_store_wait(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder b = lco_builder_init(&program, block);
   const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index value = lco_fixed(LCO_REG_VGPR, 1);
   expect(lco_build_s_mov_b32(&b, lco_predicate(1), lco_constant(0)), "empty p1");
   struct lco_instr *load = lco_build_load_sm_b32(&b, value, addr);
   expect(load && lco_build_store_sm_b32(&b, value, addr) &&
          lco_build_b(&b, lco_constant(0)), "issue an unseeded loop store");
   load->gate = lco_predicate(1);
   char error[160];
   expect(lco_place_physical_waits(&program, error, sizeof(error)), error);
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)), error);
   struct lco_instr *wait = block->instructions[1];
   expect(wait->opcode == LCO_OPCODE_CHECK && wait->check_domain == 8 &&
          wait->gate.kind == LCO_INDEX_UNDEF && block->instructions[2] == load,
          "drain the preceding iteration before the empty-mask load");
   wait->gate = lco_predicate(1);
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)), "CHECK has no PJ2");
   wait->gate = (struct lco_index){0};
   wait->opcode = LCO_OPCODE_NOP;
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "deleting the loop-head drain leaves the previous store in flight");
   lco_program_finish(&program);
}

void
test_hazard_wait_guard(void)
{
   /* A consumer of an asynchronous memory result must be separated from
    * it by a check; the generated wait class is what the guard keys on. */
   struct lco_program program;
   struct lco_block *block;
   struct lco_builder builder;
   char error[160] = {0};

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A5 red block");
   builder = lco_builder_init(&program, block);
   struct lco_index loaded = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index moved = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_load_v_flat_b32(
             &builder, loaded, lco_fixed(LCO_REG_VGPR, 0),
             lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_SGPR, 0),
             lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_v_mov_b32(&builder, moved, loaded) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "build a load consumer before the wait");
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a consumer before a memory wait is rejected (A5)");
   lco_program_finish(&program);

   memset(error, 0, sizeof(error));
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A5 green block");
   builder = lco_builder_init(&program, block);
   loaded = lco_temp(&program, LCO_REG_VGPR);
   moved = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_load_v_flat_b32(
             &builder, loaded, lco_fixed(LCO_REG_VGPR, 0),
             lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_SGPR, 0),
             lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_check(&builder) &&
             lco_build_v_mov_b32(&builder, moved, loaded) &&
             lco_build_exit(&builder),
          "build a load with its wait");
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a checked memory result passes the hazard guard (A5)");
   lco_program_finish(&program);
}


void
test_hazard_scalar_wait_guard(void)
{
   struct lco_program program;
   struct lco_block *block;
   struct lco_builder builder;
   char error[160] = {0};

   /* A scalar load's result is an SGPR, and a guard that only looks at VGPR
    * consumers leaves this early scalar read unchecked. */
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A5 scalar red block");
   builder = lco_builder_init(&program, block);
   struct lco_index flat[4];
   for (unsigned i = 0; i < 4; ++i)
      flat[i] = lco_temp(&program, LCO_REG_SGPR);
   struct lco_index moved = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_load_s_flat_w4(&builder, flat[0], flat[1], flat[2],
                                   flat[3], lco_fixed(LCO_REG_SGPR, 4),
                                   lco_fixed(LCO_REG_SGPR, 5),
                                   lco_constant(0)) &&
             lco_build_s_mov_b32(&builder, moved, flat[0]) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "build a scalar load consumer before the wait");
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a scalar consumer before its wait is rejected (R2-CORR-14)");
   lco_program_finish(&program);

   memset(error, 0, sizeof(error));
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A5 scalar green block");
   builder = lco_builder_init(&program, block);
   for (unsigned i = 0; i < 4; ++i)
      flat[i] = lco_temp(&program, LCO_REG_SGPR);
   moved = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_load_s_flat_w4(&builder, flat[0], flat[1], flat[2],
                                   flat[3], lco_fixed(LCO_REG_SGPR, 4),
                                   lco_fixed(LCO_REG_SGPR, 5),
                                   lco_constant(0)) &&
             lco_build_check(&builder) &&
             lco_build_s_mov_b32(&builder, moved, flat[0]) &&
             lco_build_exit(&builder),
          "build a scalar load with its wait");
   expect(lco_verify_hazard_waits(&program, error, sizeof(error)),
          "a checked scalar result passes the hazard guard");
   lco_program_finish(&program);
}

struct cancel_at_work {
   const struct lco_compile_stats *stats;
   unsigned threshold;
};

static bool
cancel_pressure_request(void *data)
{
   const struct cancel_at_work *cancel = data;
   return cancel->stats->work_units >= cancel->threshold;
}

static void
count_packed(const struct lco_program *program, void *data)
{
   size_t *instructions = data;
   for (unsigned b = 0; b < program->block_count; ++b)
      *instructions += program->blocks[b]->instruction_count;
}

void
test_scratch_spill_retry(void)
{
   size_t observed = 0;
   struct lco_compile_stats stats = {.observe_packed = count_packed, .observer_data = &observed};
   struct lco_compile_options options = {
      .stats = &stats,
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      /* Exercise the post-RA retry itself; the pre-selection spiller would
       * otherwise make this shader fit on the first attempt. */
      .test_options = &(const struct lco_test_options){.disable_pre_scratch_spill = true},
   };

   /* This test drives the allocator's retry, so the two other rescue paths
    * have to be off for both halves: the NIR spiller (LOONG_SCRATCH_SPILL, 0
    * disables it) and the IR LDS spill (LCO_RA_IR_SPILL, on by default), which
    * would otherwise park the 260 values in shared memory - the first half
    * would compile instead of refusing, and the second would succeed with
    * scratch_size 0.  Neither variable may be left set: the unit tests share
    * one process (the harness restores the environment between tests, but a
    * test that needs a knob should say so itself). */
   setenv("LOONG_SCRATCH_SPILL", "0", 1);
   setenv("LCO_RA_IR_SPILL", "0", 1);
   nir_shader *refused_nir = build_vgpr_pressure_nir();
   struct lco_binary refused = {0};
   expect(lco_compile_shader_nir(refused_nir, &options, &refused) != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_VGPR_EXHAUSTED && !observed,
          "A2: with the spiller disabled the shader is refused");
   lco_binary_finish(&refused);
   ralloc_free(refused_nir);
   unsetenv("LOONG_SCRATCH_SPILL");

   nir_shader *retried_nir = build_vgpr_pressure_nir();
   struct lco_binary retried = {0};
   enum lco_status retried_status =
      lco_compile_shader_nir(retried_nir, &options, &retried);
   if (retried_status != LCO_SUCCESS)
      fprintf(stderr, "A2 retry status %d stage %d: %s\n",
              (int)retried_status, (int)retried.completed_stage, retried.error);
   expect(retried_status == LCO_SUCCESS && observed == retried.instruction_count &&
             retried.info.scratch_size > 0 &&
             (retried.rescues_succeeded & LCO_RESCUE_SCRATCH_SPILL),
          "A2: the retry spills to scratch and compiles the pressure shader");
   if (getenv("LCO_TIME_STAGES"))
      fprintf(stderr, "A2 retry: %zu instructions, scratch=%u bytes\n",
              retried.instruction_count, retried.info.scratch_size);
   /* Derive the limit from this input on the selected allocator. Aborting
    * each prefix exercises the nested retries without pinning their count. */
   const unsigned total_work = stats.work_units;
   lco_alloc_accounting(true);
   for (unsigned limit = 1; limit < total_work; ++limit) {
      for (unsigned cancel = 0; cancel <= 1; ++cancel) {
         struct cancel_at_work trigger = {.stats = &stats, .threshold = limit};
         options.attempt_limit = cancel ? 0 : limit;
         options.is_cancelled = cancel ? cancel_pressure_request : NULL;
         options.cancel_data = &trigger;
         nir_shader *limited = build_vgpr_pressure_nir();
         struct lco_binary output = {0};
         const enum lco_status status = lco_compile_shader_nir(limited, &options, &output);
         expect(status == (cancel ? LCO_ERROR_CANCELLED : LCO_ERROR_ATTEMPT_LIMIT) &&
                   output.status == status &&
                   output.failure == lco_failure_reason_for_status(status) &&
                   !output.code && !output.code_size && !output.ra_demand.valid,
                "a stopped request releases its binary and identifies the cause");
         lco_binary_finish(&output);
         ralloc_free(limited);
         if (lco_alloc_live_blocks()) {
            fprintf(stderr, "pressure request limit %u, cancel %u\n", limit, cancel);
            lco_alloc_dump_live(stderr);
         }
         expect(!lco_alloc_live_blocks(), "release all stopped attempt state");
      }
   }
   options.is_cancelled = NULL;
   options.cancel_data = NULL;
   options.attempt_limit = total_work;
   nir_shader *again = build_vgpr_pressure_nir();
   struct lco_binary output = {0};
   expect(lco_compile_shader_nir(again, &options, &output) == LCO_SUCCESS &&
             output.code_size == retried.code_size &&
             !memcmp(output.code, retried.code, retried.code_size),
          "a fresh request with sufficient work recovers the same shader");
   lco_binary_finish(&output);
   ralloc_free(again);
   expect(!lco_alloc_live_blocks(), "release the completed retry");
   lco_alloc_accounting(false);
   lco_binary_finish(&retried);
   ralloc_free(retried_nir);
   unsetenv("LCO_RA_IR_SPILL");
}

void
test_compute_scratch_spill_requires_staged_push_constants(void)
{
   struct lco_compile_stats stats = {0};
   struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_pressure_remat_retry = true,
         .disable_pre_scratch_spill = true,
      },
      .stats = &stats,
      .validate_ir = true,
      .abi.cs_implicit_arg_staged = true,
   };
   unsetenv("LOONG_SCRATCH_SPILL");
   unsetenv("LOONGVK_PROBE_FORCE_SCRATCH_SPILL");
   setenv("LCO_RA_IR_SPILL", "0", 1);

   nir_shader *source = build_vgpr_pressure_nir();
   nir_shader *nir = nir_shader_clone(NULL, source);
   struct lco_binary binary = {0};
   enum lco_status status = lco_compile_shader_nir(nir, &options, &binary);
   const unsigned initial_attempts = stats.machine_attempts;
   expect(status != LCO_SUCCESS && initial_attempts > 0 &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED && !binary.code &&
             !binary.code_size && !(binary.rescues_attempted & LCO_RESCUE_SCRATCH_SPILL),
          "machine allocation exhausts VGPRs without publishing an unstaged private segment");
   lco_binary_finish(&binary);
   ralloc_free(nir);

   options.abi.cs_push_constant_staged = true;
   nir = nir_shader_clone(NULL, source);
   status = lco_compile_shader_nir(nir, &options, &binary);
   expect(status == LCO_SUCCESS && binary.code && binary.code_size &&
             binary.info.scratch_size && (binary.rescues_succeeded & LCO_RESCUE_SCRATCH_SPILL) &&
             stats.machine_attempts > initial_attempts,
          "staging alone enables the NIR retry and a private segment for the same request");
   lco_binary_finish(&binary);
   ralloc_free(nir);

   options.scratch_spill_budget = 1;
   nir = nir_shader_clone(NULL, source);
   status = lco_compile_shader_nir(nir, &options, &binary);
   expect(status != LCO_SUCCESS && binary.failure == LCO_FAILURE_SCRATCH_BUDGET &&
             (binary.rescues_attempted & LCO_RESCUE_SCRATCH_SPILL) &&
             !(binary.rescues_succeeded & LCO_RESCUE_SCRATCH_SPILL) &&
             stats.machine_attempts == initial_attempts + 1 &&
             !binary.code && !binary.code_size,
          "exhausting the single NIR retry retains its typed reason and no binary");
   lco_binary_finish(&binary);
   ralloc_free(nir);
   ralloc_free(source);
   unsetenv("LCO_RA_IR_SPILL");
}

/* Limit the scratch retry to one spilled value on an input whose
 * register pressure exceeds the file by several values. */
void
test_scratch_spill_budget(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_pre_scratch_spill = true,
      },
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      .scratch_spill_budget = 1,
   };
   unsetenv("LOONG_SCRATCH_SPILL");
   /* The IR LDS spill is a rescue path of its own and would compile the shader
    * before the budget contract is reached. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   nir_shader *nir = build_vgpr_pressure_nir();
   struct lco_binary binary = {0};
   const enum lco_status status = lco_compile_shader_nir(nir, &options, &binary);
   expect(status != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_SCRATCH_BUDGET,
          "an explicit scratch budget fails closed instead of escalating");
   lco_binary_finish(&binary);
   ralloc_free(nir);
   unsetenv("LCO_RA_IR_SPILL");
}
void
test_scratch_bytes_budget(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
   };
   /* This test is about the *byte budget* accounting, not about which carrier
    * wins: the estimate alone leaves a 32-lane workgroup to the IR LDS spill
    * (review WP-02f), so force a private scratch segment the way the primitive
    * test above does. */
   setenv("LOONG_SCRATCH_SPILL", "8", 1);

   nir_shader *plain_nir = build_vgpr_pressure_nir();
   struct lco_binary plain = {0};
   expect(lco_compile_shader_nir(plain_nir, &options, &plain) == LCO_SUCCESS,
          "the pressure shader compiles without a scratch byte budget");
   expect(plain.info.scratch_size > 0,
          "the pressure shader really does use scratch");
   const uint32_t used = plain.info.scratch_size;
   lco_binary_finish(&plain);
   ralloc_free(plain_nir);
   if (!used) {
      unsetenv("LOONG_SCRATCH_SPILL");
      return;
   }

   struct lco_compile_options tight = options;
   tight.scratch_bytes_budget = used - 1;
   nir_shader *tight_nir = build_vgpr_pressure_nir();
   struct lco_binary refused = {0};
   const enum lco_status status =
      lco_compile_shader_nir(tight_nir, &tight, &refused);
   expect(status != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_SCRATCH_BUDGET,
          "a scratch byte budget below the real need fails closed");
   lco_binary_finish(&refused);
   ralloc_free(tight_nir);

   struct lco_compile_options exact = options;
   exact.scratch_bytes_budget = used;
   nir_shader *exact_nir = build_vgpr_pressure_nir();
   struct lco_binary fits = {0};
   expect(lco_compile_shader_nir(exact_nir, &exact, &fits) == LCO_SUCCESS &&
             fits.info.scratch_size == used,
          "a budget equal to the real need is accepted exactly");
   lco_binary_finish(&fits);
   ralloc_free(exact_nir);
   unsetenv("LOONG_SCRATCH_SPILL");
}
void
test_scratch_spill_pre_ra(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_scratch_retry = true,
      },
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
   };

   /* The pre-selection spiller is the last carrier, not the first one: with the
    * IR LDS spill available the estimate declines to spill and LDS parks the
    * values instead (see the tail of this test).  Hold the IR spill off so both
    * halves still exercise the estimate, exactly as the branched sibling does. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   nir_shader *pressure = build_vgpr_pressure_nir();
   struct lco_binary binary = {0};
   enum lco_status status = lco_compile_shader_nir(pressure, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "P2-5 pre-RA status %d: %s\n", (int)status,
              binary.error);
   expect(status == LCO_SUCCESS && binary.info.scratch_size > 0,
          "P2-5: the pre-selection spiller makes the first attempt fit");
   unsetenv("LCO_RA_IR_SPILL");
   if (getenv("LCO_TIME_STAGES"))
      fprintf(stderr, "P2-5 pre-RA: %zu instructions, scratch=%u bytes\n",
              binary.instruction_count, binary.info.scratch_size);
   lco_binary_finish(&binary);
   ralloc_free(pressure);

   /* Both rescue paths off for the control: with the NIR spiller disabled the
    * IR LDS spill would still park the 260 values and the compile would
    * succeed. */
   setenv("LOONG_SCRATCH_SPILL", "0", 1);
   setenv("LCO_RA_IR_SPILL", "0", 1);
   pressure = build_vgpr_pressure_nir();
   memset(&binary, 0, sizeof(binary));
   status = lco_compile_shader_nir(pressure, &options, &binary);
   expect(status != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "P2-5: without the spiller the pre-RA path still refuses");
   lco_binary_finish(&binary);
   ralloc_free(pressure);
   unsetenv("LCO_RA_IR_SPILL");
   unsetenv("LOONG_SCRATCH_SPILL");

   /* A shader under the pressure threshold must not grow a scratch segment:
    * the proactive path may only change shaders that would otherwise fail. */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO pre-RA low pressure");
   b.shader->info.workgroup_size[0] = 1;
   nir_def *value = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x1000),
                                    .align_mul = 4);
   nir_store_global(&b, value, nir_imm_int64(&b, 0x2000), .write_mask = 0x1,
                    .align_mul = 4);
   struct lco_binary plain = {0};
   expect(lco_compile_shader_nir(b.shader, &options, &plain) == LCO_SUCCESS &&
             plain.info.scratch_size == 0,
          "P2-5: a low-pressure compute shader keeps scratch_size at zero");
   lco_binary_finish(&plain);
   ralloc_free(b.shader);

   /* Review WP-02f: the pre-selection spiller used to fire on any compute
    * shader whose estimated scalar peak passed 230, and every value it parked
    * went to the private scratch segment, whose accesses are 64-bit absolute
    * addresses -- seven instructions of address arithmetic per access on
    * pressure_spill.comp, 55.2% of that shader (round3 section R5).  The IR LDS
    * spill parks the same values far more cheaply, so the estimate now
    * subtracts what the workgroup's LDS window can hold: a 32-lane group parks
    * floor(64 KiB / (4 * 32)) = 512 values, which covers this fixture's 260, so
    * no scratch segment is created and the first attempt still fits.  The two
    * halves above keep covering the other direction (LDS carrier off ->
    * the estimate spills). */
   nir_shader *lds = build_vgpr_pressure_nir();
   struct lco_binary lds_binary = {0};
   enum lco_status lds_status =
      lco_compile_shader_nir(lds, &options, &lds_binary);
   if (lds_status != LCO_SUCCESS)
      fprintf(stderr, "WP-02f lds-covered status %d: %s\n", (int)lds_status,
              lds_binary.error);
   expect(lds_status == LCO_SUCCESS && lds_binary.info.scratch_size == 0,
          "WP-02f: the LDS window covers a 32-lane pressure shader, so the "
          "pre-selection spiller stays out of the private segment");
   lco_binary_finish(&lds_binary);
   ralloc_free(lds);
}

void
test_compute_spill_launch_limit(void)
{
   struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
   };

   for (unsigned profile = 0; profile < 2; ++profile) {
      options.abi.cs_lds_limit = profile ? LCO_ABI_VK_CS_LDS_BYTES : 0;
      nir_shader *nir = build_vgpr_pressure_nir();
      nir->info.shared_size = LCO_ABI_VK_CS_LDS_BYTES;
      struct lco_binary binary = {0};
      expect(lco_compile_shader_nir(nir, &options, &binary) == LCO_SUCCESS,
             "compile the pressure shader for the selected launch");
      if (profile)
         expect(binary.info.shared_size == nir->info.shared_size && binary.info.scratch_size,
                "at the Vulkan limit all additional storage goes to private scratch");
      else
         expect(binary.info.shared_size > nir->info.shared_size && !binary.info.scratch_size,
                "the larger LDS layout fits the same spill after the application's words");
      lco_binary_finish(&binary);
      ralloc_free(nir);
   }
}

/* Multi-block control: the 260 values are used only inside one arm of
 * an if.  The estimator must see them live across the branch (CFG live_out),
 * not by textual position, and spill them before the first selection. */
void
test_scratch_spill_pre_ra_branched(void)
{
   const struct lco_compile_options options = {
      .test_options = &(const struct lco_test_options){
         .disable_scratch_retry = true,
      },
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
   };

   /* Both halves exercise the NIR pre-selection spiller, so the IR LDS spill is
    * held off: it is a second rescue (on by default) and would hide whether the
    * pressure estimate spilled enough by itself. */
   setenv("LCO_RA_IR_SPILL", "0", 1);
   nir_shader *pressure = build_vgpr_pressure_branched_nir();
   struct lco_binary binary = {0};
   enum lco_status status = lco_compile_shader_nir(pressure, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "P2-5 branched status %d: %s\n", (int)status,
              binary.error);
   expect(status == LCO_SUCCESS && binary.info.scratch_size > 0,
          "P2-5: a branched pressure shader spills before selection");
   if (getenv("LCO_TIME_STAGES"))
      fprintf(stderr, "P2-5 branched: %zu instructions, scratch=%u bytes\n",
              binary.instruction_count, binary.info.scratch_size);
   lco_binary_finish(&binary);
   ralloc_free(pressure);

   /* The control: with the NIR spiller off, nothing else rescues it. */
   setenv("LOONG_SCRATCH_SPILL", "0", 1);
   pressure = build_vgpr_pressure_branched_nir();
   memset(&binary, 0, sizeof(binary));
   status = lco_compile_shader_nir(pressure, &options, &binary);
   expect(status != LCO_SUCCESS &&
             binary.failure == LCO_FAILURE_VGPR_EXHAUSTED,
          "P2-5: the branched shader is refused when the spiller is off");
   lco_binary_finish(&binary);
   ralloc_free(pressure);
   unsetenv("LOONG_SCRATCH_SPILL");
   unsetenv("LCO_RA_IR_SPILL");
}
