/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_alloc.h"
#include "lco_passes.h"
#include "lco_test_util.h"

#include <string.h>

void
test_uniform_narrowing_gate(void)
{
   /* A VGPR->SGPR copy is only sound when the source is wave-uniform.
    * With uniformity marked, a copy from a per-lane producer must be
    * rejected instead of silently taking lane 0. */
   struct lco_program program;
   struct lco_block *block;
   struct lco_builder builder;
   char error[160] = {0};

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A7 red block");
   builder = lco_builder_init(&program, block);
   struct lco_index lane = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index scalar = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_load_v_flat_b32(
             &builder, lane, lco_fixed(LCO_REG_VGPR, 0),
             lco_fixed(LCO_REG_VGPR, 1), lco_fixed(LCO_REG_SGPR, 0),
             lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_build_check(&builder) &&
             lco_build_p_copy(&builder, scalar, lane) &&
             lco_build_exit(&builder),
          "build a per-lane load narrowed to a scalar");
   expect(lco_program_mark_uniform(&program) &&
             !lco_lower_program(&program, error, sizeof(error)),
          "a per-lane VGPR->SGPR copy is rejected (A7)");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   builder = lco_builder_init(&program, block);
   lane = lco_temp(&program, LCO_REG_VGPR);
   scalar = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_v_mov_b32(&builder, lane, lco_constant(1)) &&
             lco_build_v_mov_b32(&builder, lane, lco_constant(2)) &&
             lco_build_p_copy(&builder, scalar, lane),
          "build a narrowing from two masked definitions");
   block->instructions[1]->gate = lco_predicate(1);
   expect(lco_program_mark_uniform(&program) &&
             !lco_lower_program(&program, error, sizeof(error)),
          "different constants under different masks cannot narrow to a scalar");
   lco_program_finish(&program);

   memset(error, 0, sizeof(error));
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create A7 green block");
   builder = lco_builder_init(&program, block);
   struct lco_index uniform_lane = lco_temp(&program, LCO_REG_VGPR);
   scalar = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_v_mov_b32(&builder, uniform_lane, lco_constant(7)) &&
             lco_build_p_copy(&builder, scalar, uniform_lane) &&
             lco_build_exit(&builder),
          "build a uniform-move narrowed to a scalar");
   expect(lco_program_mark_uniform(&program) &&
             lco_lower_program(&program, error, sizeof(error)),
          "a proven-uniform VGPR can be narrowed to a scalar");
   lco_program_finish(&program);
}

/* Mark a logical value uniform, then change just one incoming producer or
 * the installed predicate between parking and reloading it. */
void
test_uniform_reaching_reload(void)
{
   enum { SAME, SECOND_WRITER, NEW_MASK, AFTER_RELOAD };
   for (unsigned mode = SAME; mode <= AFTER_RELOAD; ++mode) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_COMPUTE);
      struct lco_builder b[3];
      for (unsigned i = 0; i < ARRAY_SIZE(b); ++i)
         b[i] = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index base = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index victim = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index addr = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index reload_addr = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index reload = lco_temp(&program, LCO_REG_VGPR);
      const struct lco_index scalar = lco_fixed(LCO_REG_SGPR, 15);
      expect(lco_build_v_mov_b32(&b[0], base, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_build_v_mov_imm_b32(&b[0], victim, lco_constant(17)) &&
             lco_build_cb(&b[0], lco_fixed(LCO_REG_SGPR, 8), lco_constant(2)),
             "the entry broadcasts a word before the diamond");
      expect(lco_build_v_add_imm_u32(&b[2], addr, base, lco_constant(0)), "address the private LDS slice");
      struct lco_instr *store = lco_build_store_sm_b32(&b[2], victim, addr);
      expect(store && lco_build_check(&b[2]) &&
             lco_program_mark_uniform(&program) && store->srcs[0].uniformity == LCO_UNIFORM_YES,
             "the first producer was uniform when the spill was selected");
      if (mode == SECOND_WRITER)
         expect(lco_build_v_mov_b32(&b[1], victim, lco_fixed(LCO_REG_VGPR, 1)),
                "one edge replaces the word with lane-specific input");
      if (mode == NEW_MASK)
         expect(lco_build_s_mov_b32(&b[2], lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE),
                                    lco_fixed(LCO_REG_SGPR, 10)), "install a new p0 before reloading");
      expect(lco_build_v_add_imm_u32(&b[2], reload_addr, base, lco_constant(0)), "rebuild the same address");
      struct lco_instr *load = lco_build_load_sm_b32(&b[2], reload, reload_addr);
      expect(load && lco_build_check(&b[2]), "reload the word and wait");
      if (mode == AFTER_RELOAD)
         expect(lco_build_s_mov_b32(&b[2], lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE),
                                    lco_fixed(LCO_REG_SGPR, 10)), "install a new p0 at the use");
      struct lco_instr *copy = lco_build_p_copy(&b[2], scalar, reload);
      expect(copy && lco_build_exit(&b[2]), "consume the reload with implicit scalar narrowing");
      copy->srcs[0].uniformity = LCO_UNIFORM_YES;
      store->spill_origin = load->spill_origin = victim.value + 1;
      store->is_spill_access = load->is_spill_access = true;
      unsigned crossed;
      char error[192] = {0};
      expect(lco_ir_spill_verify_lds_slots(&program, LCO_EVAL_LANES, &crossed, error, sizeof(error)) ==
                LCO_SUCCESS && crossed == (mode == NEW_MASK), error);
      if (mode == SAME) {
         for (unsigned nth = 1; ; ++nth) {
            size_t before = lco_alloc_failure_count();
            lco_alloc_fail_after(nth);
            bool ok = lco_check_uniform_copies(&program, error, sizeof(error));
            lco_alloc_fail_after(0);
            if (before == lco_alloc_failure_count()) {
               expect(ok, "replay the complete uniform proof after allocation failures");
               break;
            }
            expect(!ok && program.failure == LCO_FAILURE_OUT_OF_MEMORY,
                   "report an allocation failure at the narrowing proof");
            program.failure = LCO_FAILURE_NONE;
         }
      }
      bool lowered = lco_eliminate_ssa(&program, error, sizeof(error));
      expect(lowered == (mode == SAME) && (lowered || strstr(error, "proven uniform source")),
             "only a same-domain reload of the reaching uniform word can narrow");
      if (lowered) {
         for (unsigned branch = 0; branch < 2; ++branch) {
            struct lco_eval state;
            lco_eval_init(&state, 0);
            state.sgpr[8] = branch;
            for (unsigned lane = 0; lane < state.lanes; ++lane) {
               state.vgpr[0][lane] = lane * 4;
               state.vgpr[1][lane] = 90 + lane;
            }
            expect(lco_eval_run(&program, &state) && state.sgpr[15] == 17,
                   "both edges narrow the original word");
            for (unsigned lane = 0; lane < state.lanes; ++lane)
               expect(state.shared[lane] == 17, "each invocation parked its own equal word");
         }
      }
      lco_program_finish(&program);
   }

   struct lco_program explicit;
   lco_program_init(&explicit, MESA_SHADER_COMPUTE);
   struct lco_builder builder = lco_builder_init(&explicit, lco_program_create_block(&explicit));
   expect(lco_build_v_firstv2s_b32(&builder, lco_fixed(LCO_REG_SGPR, 15), lco_fixed(LCO_REG_VGPR, 1)) &&
          lco_build_exit(&builder), "request an explicit active-lane read");
   for (unsigned lane = 0; lane < 2; ++lane) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.vgpr[1][0] = 90;
      state.vgpr[1][1] = 91;
      state.mask[0] = 1u << lane;
      expect(lco_eval_run(&explicit, &state) && state.sgpr[15] == 90 + lane,
             "the sole participating lane supplies the scalar word");
   }
   lco_program_finish(&explicit);
}

void
test_masked_lds_spill_reload(void)
{
   struct lco_program p;
   lco_program_init(&p, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&p, lco_program_create_block(&p));
   const struct lco_index base = lco_temp(&p, LCO_REG_VGPR);
   const struct lco_index victim = lco_temp(&p, LCO_REG_VGPR);
   const struct lco_index reload = lco_temp(&p, LCO_REG_VGPR);
   const struct lco_index p0 = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
   expect(lco_build_v_mov_b32(&b, base, lco_fixed(LCO_REG_VGPR, 0)),
          "capture each invocation's private LDS address");
   struct lco_instr *load = NULL;
   for (unsigned access = 0; access < 3; ++access) {
      if (access < 2)
         expect(lco_build_v_mov_b32(&b, victim, lco_fixed(LCO_REG_VGPR, 4 + access)),
                "define the next spill word for every lane");
      if (access)
         expect(lco_build_s_mov_b32(&b, p0, lco_fixed(LCO_REG_SGPR, 6 + access)),
                "gate the overwrite, then restore the launch mask");
      struct lco_index addr = lco_temp(&p, LCO_REG_VGPR);
      expect(lco_build_v_add_imm_u32(&b, addr, base, lco_constant(0)), "address the same slot");
      struct lco_instr *memory = access < 2 ? lco_build_store_sm_b32(&b, victim, addr)
                                            : lco_build_load_sm_b32(&b, reload, addr);
      if (access == 2)
         load = memory;
      expect(memory && lco_build_check(&b), "complete each LDS access");
      memory->is_spill_access = true;
      memory->spill_origin = victim.value + 1;
   }
   expect(lco_build_exit(&b), "finish the reload");
   char error[160] = {0};
   unsigned crossed = 0;
   expect(lco_ir_spill_verify_lds_slots(&p, 32, &crossed, error, sizeof(error)) == LCO_SUCCESS, error);
   expect(crossed == 1 && !load->same_domain_lds_reload, "the verified reload crosses the mask restoration");
   const uint32_t masks[] = {0, UINT32_MAX, 0x80018001, 0x7ffe7ffe, 0xaaaaaaaa,
                             0x55555555, 1, 0x80000000};
   for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.lanes = 32;
      state.mask[0] = state.sgpr[8] = UINT32_MAX;
      state.sgpr[7] = masks[m];
      for (unsigned i = 0; i < ARRAY_SIZE(state.shared); ++i)
         state.shared[i] = 0xdecafbad;
      for (unsigned lane = 0; lane < state.lanes; ++lane) {
         state.vgpr[0][lane] = (1 + lane) * 4;
         state.vgpr[4][lane] = 100 + lane;
         state.vgpr[5][lane] = 200 + lane;
      }
      expect(lco_eval_run(&p, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < state.lanes; ++lane) {
         uint32_t expected = (masks[m] & BITFIELD_BIT(lane) ? 200 : 100) + lane;
         expect(state.temps[reload.value][lane] == expected &&
                state.shared[1 + lane] == expected, "reload the last active writer for each lane");
      }
      expect(state.shared[0] == 0xdecafbad && state.shared[33] == 0xdecafbad,
             "preserve both neighboring LDS words");
   }
   lco_program_finish(&p);
}
