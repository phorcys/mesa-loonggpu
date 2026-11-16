/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Wide (64-bit) selection tests. */

#include "tests/lco_eval.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_ra_verify.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_f64_pair_refusals(void)
{
   char error[160];
   struct lg200_instruction encoding;

   struct lco_instr *odd_pair = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   expect(odd_pair &&
              lco_instr_set_def(odd_pair, 0, lco_fixed(LCO_REG_VGPR, 3)) &&
              lco_instr_set_def(odd_pair, 1, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(odd_pair, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(odd_pair, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(odd_pair, 2, lco_fixed(LCO_REG_VGPR, 2)) &&
              lco_instr_set_src(odd_pair, 3, lco_fixed(LCO_REG_VGPR, 3)) &&
              !lco_pack_instruction(odd_pair, &encoding, error, sizeof(error)),
          "64-bit pair results must be even-aligned");
   free(odd_pair);

   struct lco_instr *unequal_const = lco_instr_create(LCO_OPCODE_V_ADD_F64);
   expect(unequal_const &&
              lco_instr_set_def(unequal_const, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_def(unequal_const, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(unequal_const, 0, lco_constant(0)) &&
              lco_instr_set_src(unequal_const, 1, lco_constant(1)) &&
              lco_instr_set_src(unequal_const, 2, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(unequal_const, 3, lco_fixed(LCO_REG_VGPR, 1)) &&
              !lco_pack_instruction(unequal_const, &encoding, error,
                                    sizeof(error)),
          "unequal pair constants are not inline-replicated");
   free(unequal_const);
}

/* The scalar swap and a divergent select use the same physical register
 * file. The compare result must survive destruction of the copy bundle. */
void
test_scalar_parallel_copy_cycle(void)
{
   for (unsigned fixed_mask = 0; fixed_mask < 2; ++fixed_mask) {
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_FRAGMENT);
      struct lco_block *block = lco_program_create_block(&program);
      struct lco_builder b = lco_builder_init(&program, block);
      const struct lco_index s0 = lco_fixed(LCO_REG_SGPR, 0);
      const struct lco_index s1 = lco_fixed(LCO_REG_SGPR, 1);
      const struct lco_index mask = fixed_mask ? lco_fixed(LCO_REG_LANE_MASK, 2)
                                               : lco_temp(&program, LCO_REG_LANE_MASK);
      struct lco_instr *cmp = lco_build_v_cmp_eq_u32(
         &b, mask, lco_fixed(LCO_REG_VGPR, 0), lco_fixed(LCO_REG_VGPR, 1));
      expect(cmp && lco_build_p_parallelcopy_s2(&b, s0, s1, s1, s0) &&
                lco_build_v_select_b32(&b, lco_fixed(LCO_REG_VGPR, 2), s0, s1, mask) &&
                lco_build_exit(&b), "build a live mask across a scalar swap");

      char error[160] = {0};
      unsigned sgprs = 0, vgprs = 0;
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(lco_eliminate_ssa(&program, error, sizeof(error)), error);

      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[0] = 0x12345678;
      state.sgpr[1] = 0xabcdef01;
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[0][lane] = lane & 1;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      expect(state.sgpr[0] == 0xabcdef01 && state.sgpr[1] == 0x12345678,
             "the two scalar words are exchanged");
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         expect(state.vgpr[2][lane] == ((lane & 1) ? 0x12345678 : 0xabcdef01),
                "the select uses the original compare bit in each lane");
      if (fixed_mask)
         expect(mask.value < sgprs, "the launch covers the scalar holding the mask");
      lco_program_finish(&program);
   }
}

/* A register-addressed SIO write names its descriptor VGPR by number.
 * A live-in descriptor has no defining instruction to reserve that word. */
void
test_parallel_copy_sio_descriptor(void)
{
   const unsigned slots[] = {2, 31};
   for (unsigned i = 0; i < ARRAY_SIZE(slots); ++i) {
      const unsigned slot = slots[i];
      struct lco_program program;
      lco_program_init(&program, MESA_SHADER_GEOMETRY);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const struct lco_index v0 = lco_fixed(LCO_REG_VGPR, 0);
      const struct lco_index v1 = lco_fixed(LCO_REG_VGPR, 1);
      expect(lco_build_p_parallelcopy2(&b, v0, v1, v1, v0) &&
                lco_build_siowrrot(&b, v0, lco_constant(1), lco_constant(32),
                                   lco_constant(0), lco_constant(slot)) &&
                lco_build_exit(&b), "use the copied payload and incoming SIO descriptor");

      struct lco_binary binary = {0};
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      struct lco_block *block = program.blocks[0];
      size_t at = 0;
      while (at < block->instruction_count && block->instructions[at]->opcode != LCO_OPCODE_SIOWRROT)
         ++at;
      expect(at < block->instruction_count, "find the packed SIO write");
      const unsigned vk = binary.code[2 * at] & 0xff;
      const unsigned vj = (binary.code[2 * at + 1] >> 12) & 0xff;
      expect(vk == slot && vj != vk, "the write encodes separate descriptor and payload words");
      expect(vk < binary.info.num_vgprs && vj < binary.info.num_vgprs,
             "the launch includes both registers consumed by SIO");

      struct lco_block prefix = *block;
      prefix.instruction_count = at;
      struct lco_block *blocks[] = {&prefix};
      const struct lco_program setup = {.blocks = blocks, .block_count = 1};
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.mask[0] = 1;
      state.vgpr[0][0] = 0x1234;
      state.vgpr[1][0] = 0x5678;
      state.vgpr[slot][0] = 0x100;
      expect(lco_eval_run(&setup, &state), lco_eval_unsupported_name(&state));
      expect(state.vgpr[vk][0] == 0x100 && state.vgpr[vj][0] == 0x5678,
             "the descriptor and the exchanged payload reach the encoded SIO operands");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
}

/* A swap at the end of the file still fits if the rest of the shader
 * leaves a word unused. The published count must cover every emitted move.
 * The compute ABI also owns live-in registers absent from the operands. */
void
test_parallel_copy_file_end(void)
{
   static const struct {
      mesa_shader_stage stage;
      enum lco_reg_class file;
      unsigned limit;
   } cases[] = {
      {MESA_SHADER_FRAGMENT, LCO_REG_SGPR, LCO_ABI_ORDINARY_SGPR_COUNT},
      {MESA_SHADER_FRAGMENT, LCO_REG_VGPR, LCO_ABI_VISIBLE_VGPR_COUNT},
      {MESA_SHADER_COMPUTE, LCO_REG_VGPR, LCO_ABI_COMPUTE_VGPR_COUNT},
      {MESA_SHADER_COMPUTE, LCO_REG_SGPR, LCO_ABI_ORDINARY_SGPR_COUNT},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      struct lco_program program;
      lco_program_init(&program, cases[i].stage);
      struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
      const unsigned limit = cases[i].limit;
      const bool scalar = cases[i].file == LCO_REG_SGPR;
      const struct lco_index a = lco_fixed(cases[i].file, limit - 2);
      const struct lco_index z = lco_fixed(cases[i].file, limit - 1);
      expect(scalar ? lco_build_p_parallelcopy_s2(&b, a, z, z, a)
                    : lco_build_p_parallelcopy2(&b, a, z, z, a), "build the final-word swap");
      const struct lco_index data_a = scalar ? lco_fixed(LCO_REG_VGPR, 5) : a;
      const struct lco_index data_z = scalar ? lco_fixed(LCO_REG_VGPR, 6) : z;
      const struct lco_index addr = lco_fixed(LCO_REG_VGPR, 4);
      const struct lco_index desc = lco_fixed(LCO_REG_SGPR, 16);
      if (scalar)
         expect(lco_build_v_mov_b32(&b, data_a, a) && lco_build_v_mov_b32(&b, data_z, z),
                "broadcast the two scalar results");
      expect(lco_build_store_v_buff_b32(&b, data_a, addr, desc, lco_constant(0)) &&
                lco_build_store_v_buff_b32(&b, data_z, addr, desc, lco_constant(32)) &&
                lco_build_exit(&b), "write both results to separate buffer windows");
      struct lco_binary binary = {0};
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      const unsigned reported = scalar ? binary.info.num_sgprs : binary.info.num_vgprs;
      expect(reported == limit, "the launch covers the final word without overflowing");

      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned reg = 0; reg < limit; ++reg) {
         state.sgpr[reg] = reg;
         for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
            state.vgpr[reg][lane] = reg * LCO_EVAL_LANES + lane;
      }
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[addr.value][lane] = lane * 4;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const unsigned first = scalar ? z.value : z.value * LCO_EVAL_LANES + lane;
         const unsigned second = scalar ? a.value : a.value * LCO_EVAL_LANES + lane;
         expect(state.memory[lane] == first && state.memory[8 + lane] == second,
                "both swapped words reach their buffer addresses");
         if (cases[i].stage == MESA_SHADER_COMPUTE) {
            for (unsigned v = 0; v < 3; ++v)
               expect(state.vgpr[v][lane] == v * LCO_EVAL_LANES + lane,
                      "the swap preserves the local invocation IDs");
         }
      }
      if (cases[i].stage == MESA_SHADER_COMPUTE)
         expect(state.sgpr[6] == 6 && state.sgpr[7] == 7 &&
                   state.sgpr[11] == 11 && state.sgpr[12] == 12 && state.sgpr[13] == 13,
                "the swap preserves the kernarg pointer and group IDs");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
}

/* Every word is consumed after the copy. Only the cycle needs a spare. */
void
test_parallel_copy_full_file(void)
{
   for (unsigned scalar = 0; scalar < 2; ++scalar) {
      const enum lco_reg_class file = scalar ? LCO_REG_SGPR : LCO_REG_VGPR;
      const unsigned limit = scalar ? LCO_ABI_ORDINARY_SGPR_COUNT : LCO_ABI_VISIBLE_VGPR_COUNT;
      for (unsigned cycle = 0; cycle < 2; ++cycle) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_FRAGMENT);
         struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
         const struct lco_index lo = lco_fixed(file, 0);
         const struct lco_index hi = lco_fixed(file, 1);
         const struct lco_index src = cycle ? lo : lco_constant(1);
         expect(scalar ? lco_build_p_parallelcopy_s2(&b, lo, hi, hi, src)
                       : lco_build_p_parallelcopy2(&b, lo, hi, hi, src),
                "build a copy in a fully occupied file");
         for (unsigned r = 0; r < limit; ++r) {
            struct lco_index data = lco_fixed(file, r);
            if (scalar) {
               const struct lco_index v = lco_fixed(LCO_REG_VGPR, 5);
               expect(lco_build_v_mov_b32(&b, v, data), "broadcast the scalar word");
               data = v;
            }
            expect(lco_build_store_v_buff_b32(&b, data, lco_fixed(LCO_REG_VGPR, 4),
                                               lco_fixed(LCO_REG_SGPR, 16), lco_constant(4 * r)),
                   "keep the physical word live through the copy");
         }
         expect(lco_build_exit(&b), "terminate the full-file program");
         char error[160] = {0};
         const bool lowered = lco_eliminate_ssa(&program, error, sizeof(error));
         if (cycle) {
            expect(!lowered && program.failure ==
                      (scalar ? LCO_FAILURE_SGPR_EXHAUSTED : LCO_FAILURE_VGPR_EXHAUSTED),
                   "a cycle with no scratch word reports the occupied file");
            expect(strstr(error, "parallel copy cycle"), "the diagnostic names the failed transfer");
         } else {
            expect(lowered, error);
            expect(lco_ra_verify(&program, error, sizeof(error)), error);
            struct lco_eval state;
            lco_eval_init(&state, 0);
            for (unsigned r = 0; r < limit; ++r) {
               state.sgpr[r] = 1000 + r;
               for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
                  state.vgpr[r][lane] = 1000 + r;
            }
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
               state.vgpr[4][lane] = 0;
            expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
            expect(state.memory[0] == 1001 && state.memory[1] == 1,
                   "the simultaneous copy preserves its two input words");
            for (unsigned r = 2; r < limit; ++r) {
               if (scalar)
                  expect(state.sgpr[r] == 1000 + r, "the copy preserves the other live scalars");
               else
                  for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
                     expect(state.vgpr[r][lane] == (r == 4 ? 0 : 1000 + r),
                            "the copy preserves the other live vector words");
            }
         }
         lco_program_finish(&program);
      }
   }
}

/* Enumerate all four-word source mappings, including repeated sources and
 * disjoint cycles. Source 4 is immediate, and for VGPRs source 5 is s0
 * (same register number as the first destination, in the other file). */
void
test_parallel_copy_source_matrix(void)
{
   for (unsigned scalar = 0; scalar < 2; ++scalar) {
      const unsigned choices = scalar ? 5 : 6;
      const enum lco_reg_class file = scalar ? LCO_REG_SGPR : LCO_REG_VGPR;
      for (unsigned row = 0; row < choices * choices * choices * choices; ++row) {
         struct lco_program program;
         lco_program_init(&program, MESA_SHADER_FRAGMENT);
         program.sgpr_count = program.vgpr_count = 4;
         struct lco_block *block = lco_program_create_block(&program);
         struct lco_instr *copy = lco_instr_create(
            scalar ? LCO_OPCODE_P_PARALLELCOPY_S4 : LCO_OPCODE_P_PARALLELCOPY4);
         unsigned code = row;
         uint32_t expected[4];
         struct lco_eval state;
         lco_eval_init(&state, 0);
         for (unsigned i = 0; i < 4; ++i) {
            state.sgpr[i] = 100 + i;
            state.vgpr[i][0] = 200 + i;
            const unsigned choice = code % choices;
            code /= choices;
            struct lco_index src;
            if (choice < 4) {
               src = lco_fixed(file, choice);
               expected[i] = (scalar ? 100 : 200) + choice;
            } else if (choice == 4) {
               src = lco_constant(89);
               expected[i] = 89;
            } else {
               src = lco_fixed(LCO_REG_SGPR, 0);
               expected[i] = 100;
            }
            expect(copy && lco_instr_set_def(copy, i, lco_fixed(file, i)) &&
                      lco_instr_set_src(copy, i, src), "build four-word copy");
         }
         struct lco_builder b = lco_builder_init(&program, block);
         expect(lco_block_add_instr(block, copy) && lco_build_exit(&b),
                "terminate four-word copy");
         char error[160] = {0};
         expect(lco_eliminate_ssa(&program, error, sizeof(error)), error);
         expect(lco_eval_run(&program, &state), "execute the scheduled moves");
         for (unsigned i = 0; i < 4; ++i)
            expect((scalar ? state.sgpr[i] : state.vgpr[i][0]) == expected[i],
                   "the destination reads the source from before the tuple copy");
         lco_program_finish(&program);
      }
   }
}
