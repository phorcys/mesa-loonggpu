/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_abi.h"
#include "lco_compiler.h"
#include "lco_eval.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_test_util.h"
#include "compiler/nir/nir_builder.h"

#include <stdio.h>
#include <string.h>

static unsigned
phi_count(const struct lco_block *block)
{
   unsigned count = 0;
   for (size_t i = 0; i < block->instruction_count; ++i)
      count += block->instructions[i]->opcode == LCO_OPCODE_P_PHI;
   return count;
}

static void
check_selection(bool divergent, bool wide)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "forward and loop phi selection");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *key = divergent ? lane : nir_channel(&b, nir_load_workgroup_id(&b), 0);
   nir_def *limit = nir_iand_imm(&b, key, 3);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *address = nir_ishl_imm(&b, lane, 2);
   nir_if *branch = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, key, 1), 0));
   nir_def *even = nir_iadd_imm(&b, lane, 11);
   if (wide)
      even = nir_pack_64_2x32_split(&b, even, nir_iadd_imm(&b, even, 100));
   nir_push_else(&b, branch);
   nir_def *odd = nir_iadd_imm(&b, lane, 37);
   if (wide)
      odd = nir_pack_64_2x32_split(&b, odd, nir_iadd_imm(&b, odd, 100));
   nir_pop_if(&b, branch);
   nir_def *seed = nir_if_phi(&b, even, odd);
   nir_block *join = nir_def_block(seed);

   nir_loop *loop = nir_push_loop(&b);
   nir_block *header = nir_cursor_current_block(b.cursor);
   nir_phi_instr *iteration = nir_phi_instr_create(b.shader);
   nir_phi_instr *value = nir_phi_instr_create(b.shader);
   nir_def_init(&iteration->instr, &iteration->def, 1, 32);
   nir_def_init(&value->instr, &value->def, 1, wide ? 64 : 32);
   nir_phi_instr_add_src(iteration, join, zero);
   nir_phi_instr_add_src(value, join, seed);
   nir_break_if(&b, nir_uge(&b, &iteration->def, limit));
   nir_def *step = nir_iadd_imm(&b, &iteration->def, 1);
   nir_def *next;
   if (wide) {
      nir_def *lo = nir_unpack_64_2x32_split_x(&b, &value->def);
      nir_def *hi = nir_unpack_64_2x32_split_y(&b, &value->def);
      next = nir_pack_64_2x32_split(&b, hi, lo);
   } else {
      next = nir_iadd_imm(&b, &value->def, 5);
   }
   nir_block *latch = nir_cursor_current_block(b.cursor);
   nir_phi_instr_add_src(iteration, latch, step);
   nir_phi_instr_add_src(value, latch, next);
   nir_instr_insert(nir_before_block(header), &iteration->instr);
   nir_instr_insert(nir_before_block(header), &value->instr);
   nir_pop_loop(&b, loop);
   nir_def *result = &value->def;
   if (wide) {
      nir_store_ssbo(&b, nir_unpack_64_2x32_split_y(&b, result), zero,
                     nir_iadd_imm(&b, address, 4 * LCO_EVAL_LANES), .align_mul = 4, .write_mask = 1);
      result = nir_unpack_64_2x32_split_x(&b, result);
   }
   nir_store_ssbo(&b, result, zero, address, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "phi selection");

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
          LCO_SUCCESS, error);
   unsigned forward = phi_count(program.blocks[join->index]);
   unsigned back = phi_count(program.blocks[header->index]);
   printf("%s join=%u header=%u\n", divergent ? "divergent" : "uniform", forward, back);
   expect(forward == (divergent ? 0 : 1u + wide),
          "uniform forward joins keep phi nodes through selection");
   expect(back == (divergent ? 0 : 2u + wide),
          "uniform loop headers keep phi nodes through selection");
   if (!divergent) {
      /* Reverse the header argument numbering before any pipeline pass.
       * The backedge still feeds the next iteration and the preheader the first. */
      struct lco_block *target = program.blocks[header->index];
      expect(target->phi_join && target->phi_arguments == 2, "selection publishes the loop join");
      unsigned arguments = 0;
      for (size_t b = 0; b < program.block_count; ++b) {
         for (unsigned arm = 0; arm < 2; ++arm) {
            struct lco_phi_edge *edge = &program.blocks[b]->phi_edge[arm];
            if (edge->join == target->phi_join) {
               expect(edge->argument < 2, "loop edge carries a valid argument");
               arguments |= 1u << edge->argument;
               edge->argument ^= 1;
            }
         }
      }
      expect(arguments == 3, "both incoming loop arguments are bound");
      for (size_t i = 0; i < target->instruction_count; ++i) {
         struct lco_instr *phi = target->instructions[i];
         if (phi->opcode == LCO_OPCODE_P_PHI && phi->num_srcs == 2) {
            struct lco_index first = phi->srcs[0];
            phi->srcs[0] = phi->srcs[1];
            phi->srcs[1] = first;
         }
      }
   }
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);

   for (unsigned group = 0; group < 4; ++group) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[LCO_ABI_CS_GROUP_ID_SGPR] = group;
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
         state.vgpr[0][i] = i;
      memset(state.memory, 0xa5, sizeof(state.memory));
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(state.memory); ++i) {
         unsigned key_value = divergent ? i : group;
         unsigned expected = i < LCO_EVAL_LANES
            ? i + ((key_value & 1) ? 37 : 11) + 5 * (key_value & 3)
            : 0xa5a5a5a5;
         if (wide && i < 2 * LCO_EVAL_LANES) {
            unsigned lane = i % LCO_EVAL_LANES;
            unsigned seed_word = lane + ((group & 1) ? 37 : 11);
            expected = seed_word + (((i >= LCO_EVAL_LANES) ^ (group & 1)) ? 100 : 0);
         }
         if (state.memory[i] != expected)
            fprintf(stderr, "group %u word %u: got %u expected %u\n",
                    group, i, state.memory[i], expected);
         expect(state.memory[i] == expected, "per-lane exit value and SSBO guard words");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_selection(false, false);
   check_selection(false, true);
   check_selection(true, false);
   glsl_type_singleton_decref();
   return lco_test_run_failed();
}
