/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Compute-stage selection tests. */

#include "lco_builder.h"
#include "lco_alloc.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_eval.h"
#include "lco_compiler.h"
#include "lco_gather.h"
#include "lco_isel.h"
#include "lco_nir_internal.h"
#include "lco_pack.h"
#include "lco_offline.h"
#include "loonggpu/common/loonggpu_cs_kernarg.h"
#include "lco_post_ra.h"
#include "lco_effects.h"
#include "lco_passes.h"
#include "lco_streamout.h"

#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Each invocation reads the LDS word written by its paired invocation. */
void
test_compute_shared_exchange(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO shared exchange");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   b.shader->info.shared_size = (1 + LCO_EVAL_LANES) * sizeof(uint32_t);
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, lane, 2);
   nir_store_shared(&b, nir_iadd_imm(&b, lane, 1), offset, .base = 4, .align_mul = 4);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *peer = nir_ixor(&b, offset, nir_imm_int(&b, sizeof(uint32_t)));
   nir_def *loaded = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, peer, 4), .align_mul = 4);
   nir_store_ssbo(&b, loaded, nir_imm_int(&b, 0), offset,
                  .align_mul = 4, .write_mask = 1);
   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   expect(binary.info.shared_size >= b.shader->info.shared_size, "reserve the accessed LDS window");
   const uint32_t launch = ((1u << LCO_EVAL_LANES) - 1) & 0x33333333u;
   /* One run: the hardware measurement rejected the older assumption that an
    * LDS access rewrites the masks, so the simulated clobber is gone. */
   for (unsigned trial = 0; trial < 1; ++trial) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.mask[0] = launch;
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
         state.vgpr[0][i] = i;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < LCO_EVAL_LANES; ++i)
         expect(state.memory[i] == ((launch & (1u << i)) ? (i ^ 1u) + 1u : 0),
                "only launched lanes publish their paired word");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_compute_shared_partial_store(void)
{
   const struct {
      unsigned mask, alignment, align_offset;
      unsigned offsets[2], bytes[2];
   } cases[] = {
      {0x5, 4, 0, {8, 16}, {4, 4}},
      {0xb, 8, 0, {8, 20}, {8, 4}},
      {0x3, 8, 4, {12, 16}, {4, 4}},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "LCO shared partial store");
      b.shader->info.workgroup_size[0] = 1;
      b.shader->info.shared_size = 64;
      nir_def *value = nir_imm_ivec4(&b, 11, 22, 33, 44);
      nir_store_shared(&b, value, nir_imm_int(&b, cases[c].align_offset), .base = 8,
                       .align_mul = cases[c].alignment,
                       .align_offset = cases[c].align_offset,
                       .write_mask = cases[c].mask);
      lco_preprocess_nir(b.shader);

      struct lco_program program = {0};
      char error[192] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
                LCO_SUCCESS,
             error);
      unsigned count = 0;
      unsigned offsets[2] = {0};
      unsigned bytes[2] = {0};
      for (size_t i = 0; i < program.blocks[0]->instruction_count; ++i) {
         struct lco_instr *instr = program.blocks[0]->instructions[i];
         if (lco_opcode_infos[instr->opcode].mem_space != LCO_MEM_SPACE_LDS)
            continue;
         expect(count < ARRAY_SIZE(offsets),
                "partial shared store emits only selected components");
         offsets[count] = instr->lds_offset;
         bytes[count] = instr->lds_bytes;
         ++count;
      }
      expect(count == 2 && offsets[0] == cases[c].offsets[0] &&
                offsets[1] == cases[c].offsets[1] && bytes[0] == cases[c].bytes[0] &&
                bytes[1] == cases[c].bytes[1],
             "shared access metadata follows the NIR alignment and write mask");
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

void
test_compute_shared_vector_load(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO 16-bit shared vector load");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.shared_size = 64;
   nir_def *loaded = nir_load_shared(&b, 2, 16, nir_imm_int(&b, 0),
                                     .base = 8, .align_mul = 4);
   nir_store_ssbo(&b, nir_u2u32(&b, loaded), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), .align_mul = 4, .write_mask = 3);

   struct lco_program program = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS, error);
   unsigned count = 0;
   for (size_t i = 0; i < program.blocks[0]->instruction_count; ++i) {
      const struct lco_instr *instr = program.blocks[0]->instructions[i];
      if (instr->opcode != LCO_OPCODE_LOAD_SM_U16)
         continue;
      expect(instr->lds_offset == 8 + 2 * count && instr->lds_bytes == 2,
             "16-bit vector components use consecutive LDS halfwords");
      ++count;
   }
   expect(count == 2, "both components of the shared vector load are emitted");
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

static void
test_workgroup_private_array(nir_variable_mode mode)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO wide workgroup private array");
   b.shader->info.workgroup_size[0] = 512;
   const struct glsl_type *type = glsl_array_type(glsl_uint_type(), 64, 0);
   nir_variable *array = mode == nir_var_function_temp
      ? nir_local_variable_create(b.impl, type, "private")
      : nir_variable_create(b.shader, mode, type, "private");
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_deref_instr *element = nir_build_deref_array(
      &b, nir_build_deref_var(&b, array), nir_iand_imm(&b, lane, 63));
   nir_store_deref(&b, element, lane, 1);
   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP);
   nir_store_ssbo(&b, nir_load_deref(&b, element), nir_imm_int(&b, 0),
                  nir_ishl_imm(&b, lane, 2), .align_mul = 4, .write_mask = 1);

   expect(nir_lower_workgroup_size(b.shader, 256), "lower 512 invocations to 256");
   nir_validate_shader(b.shader, "workgroup private arrays");
   const nir_variable *stores[2] = {0}, *loads[2] = {0};
   unsigned num_stores = 0, num_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_deref) {
            expect(num_stores < ARRAY_SIZE(stores), "two private stores");
            stores[num_stores++] =
               nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
         } else if (intr->intrinsic == nir_intrinsic_load_deref) {
            expect(num_loads < ARRAY_SIZE(loads), "two private loads");
            loads[num_loads++] =
               nir_deref_instr_get_variable(nir_src_as_deref(intr->src[0]));
         }
      }
   }
   expect(num_stores == 2 && num_loads == 2 && stores[0] && stores[1] &&
          stores[0] != stores[1] && stores[0] == loads[0] && stores[1] == loads[1],
          "logical subgroups preserve separate private values across a barrier");
   ralloc_free(b.shader);
}

void
test_compute_workgroup_private_array(void)
{
   test_workgroup_private_array(nir_var_function_temp);
   test_workgroup_private_array(nir_var_shader_temp);
}

/* A 41-invocation workgroup has a full wave and a nine-lane tail. Each
 * wave gathers only from its own eight active source lanes. Use different
 * input tags in the two waves and check the unlaunched output words. */
void
test_compute_subgroup_gather(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "gather from active subgroup lanes");
   b.shader->info.workgroup_size[0] = 41;
   nir_def *local = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, local, 2);
   nir_def *buffer = nir_imm_int(&b, 0);
   nir_def *data = nir_load_ssbo(&b, 1, 32, buffer, offset, .align_mul = 4);
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *peer = nir_iand_imm(&b, nir_ixor(&b, lane, nir_imm_int(&b, 5)), 7);
   nir_def *value = nir_shuffle(&b, data, peer);
   nir_store_ssbo(&b, value, buffer, offset, .write_mask = 1, .align_mul = 4);
   lco_preprocess_nir(b.shader);

   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   for (unsigned base = 0; base < 41; base += 32) {
      struct lco_eval state;
      const unsigned active = MIN2(32, 41 - base);
      uint32_t inputs[32];
      for (unsigned lane_id = 0; lane_id < ARRAY_SIZE(inputs); ++lane_id)
         inputs[lane_id] = (base + lane_id + 1) * 0x1000127;
      lco_eval_init_lanes(&state, inputs, active);
      for (unsigned i = 0; i < 64; ++i)
         state.memory[i] = 0xdeadbeef;
      for (unsigned i = 0; i < active; ++i) {
         state.memory[base + i] = inputs[i];
         state.vgpr[0][i] = base + i;
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < 64; ++i) {
         const bool launched = i >= base && i < base + active;
         expect(state.memory[i] == (launched ? inputs[((i - base) ^ 5) & 7] : 0xdeadbeef),
                "gather the requested active lane within this subgroup");
      }
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_compute_invocation_endpoints(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "compute invocation endpoints");
   b.shader->info.workgroup_size[0] = 13;
   b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_push_if(&b, nir_uge_imm(&b, lane, 3));
   nir_def *first = nir_first_invocation(&b);
   nir_def *last = nir_last_invocation(&b);
   nir_def *word = nir_ior(&b, first, nir_ishl_imm(&b, last, 8));
   nir_store_ssbo(&b, word, nir_imm_int(&b, 0), nir_ishl_imm(&b, lane, 2),
                  .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, NULL);

   lco_preprocess_nir(b.shader);
   struct lco_binary binary = {0};
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          binary.error);
   unsigned first_count = 0, last_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      struct lg200_instruction instr = {binary.code[2 * i], binary.code[2 * i + 1]};
      first_count += lg200_validate_encoding(LG200_OPCODE_S_CTZ_B32, &instr);
      last_count += lg200_validate_encoding(LG200_OPCODE_S_CLZ_B32, &instr);
   }
   expect(first_count == 1 && last_count == 1,
          "select both endpoints from the divergent execution mask");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* The same lane index is consumed in disjoint arms. A byte address built
 * in the first arm cannot be read by an invocation taking the second. */
void
test_compute_shuffle_branches(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "shuffle in disjoint arms");
   b.shader->info.workgroup_size[0] = 8;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, lane, 2);
   nir_def *buffer = nir_imm_int(&b, 0);
   nir_def *data = nir_load_ssbo(&b, 1, 32, buffer, offset, .align_mul = 4);
   nir_def *peer = nir_ixor(&b, lane, nir_imm_int(&b, 5));
   nir_def *flag = nir_read_first_invocation(&b, data);
   nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, nir_iand_imm(&b, flag, 1), 0));
   nir_def *a = nir_shuffle(&b, nir_iadd_imm(&b, data, 3), peer);
   nir_store_ssbo(&b, a, buffer, offset, .write_mask = 1, .align_mul = 4);
   nir_push_else(&b, nif);
   nir_def *z = nir_shuffle(&b, nir_iadd_imm(&b, data, 13), peer);
   nir_store_ssbo(&b, z, buffer, offset, .write_mask = 1, .align_mul = 4);
   nir_pop_if(&b, nif);
   nir_validate_shader(b.shader, "shuffle arms");
   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   for (unsigned flag_bit = 0; flag_bit < 2; ++flag_bit) {
      uint32_t inputs[8];
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
         inputs[i] = 100 * (i + 1) + flag_bit;
      struct lco_eval state;
      lco_eval_init_lanes(&state, inputs, ARRAY_SIZE(inputs));
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i) {
         state.vgpr[0][i] = i;
         state.memory[i] = inputs[i];
      }
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < ARRAY_SIZE(inputs); ++i)
         expect(state.memory[i] == inputs[i ^ 5] + (flag_bit ? 3 : 13),
                "both shuffle arms compute the byte address of the requested lane");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* CHECK can retire a shared store for one wave. A second wave reaching
 * the load needs the workgroup rendezvous selected by the execution scope. */
void
test_compute_barrier_execution_scope(void)
{
   for (unsigned rendezvous = 0; rendezvous <= 1; ++rendezvous) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &lco_nir_options, "workgroup shared exchange");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.shared_size = 64 * sizeof(uint32_t);
      nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
      nir_def *offset = nir_ishl_imm(&b, lane, 2);
      nir_store_shared(&b, lane, offset, .align_mul = 4);
      nir_barrier(&b, .execution_scope = rendezvous ? SCOPE_WORKGROUP : SCOPE_NONE,
                  .memory_scope = SCOPE_WORKGROUP, .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *peer = nir_ixor(&b, offset, nir_imm_int(&b, 32 * sizeof(uint32_t)));
      nir_def *word = nir_load_shared(&b, 1, 32, peer, .align_mul = 4);
      nir_store_ssbo(&b, word, nir_imm_int(&b, 0), offset, .align_mul = 4, .write_mask = 1);

      lco_preprocess_nir(b.shader);
      struct lco_program program = {0};
      struct lco_binary binary = {0};
      char error[160] = {0};
      expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      expect(program.block_count == 1, "the exchange has straight-line control flow");
      struct lco_block *block = program.blocks[0];
      bool stored = false, loaded = false, waited = false, met = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32)
            stored = true;
         else if (instr->opcode == LCO_OPCODE_LOAD_SM_B32)
            loaded = true;
         else if (stored && !loaded) {
            waited |= instr->opcode == LCO_OPCODE_CHECK && (instr->check_domain & 8);
            met |= instr->opcode == LCO_OPCODE_BARRIER;
         }
      }
      expect(stored && waited && loaded, "drain the shared store before the peer load");
      expect(met == rendezvous, "only workgroup execution scope synchronizes the two waves");
      lco_binary_finish(&binary);
      lco_program_finish(&program);
      ralloc_free(b.shader);
   }
}

/* A short-circuited condition produces false on one edge. Its assignment
 * must preserve the result of the comparison for lanes on the other edge. */
void
test_compute_boolean_phi(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "boolean phi across divergent arms");
   b.shader->info.workgroup_size[0] = LCO_EVAL_LANES;
   nir_def *lane = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_def *offset = nir_ishl_imm(&b, lane, 2);
   nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, lane, 1), 0));
   nir_def *even = nir_ult_imm(&b, lane, LCO_EVAL_LANES / 2);
   nir_push_else(&b, nif);
   nir_def *odd = nir_imm_bool(&b, false);
   nir_pop_if(&b, nif);
   nir_def *result = nir_b2i32(&b, nir_if_phi(&b, even, odd));
   nir_store_ssbo(&b, result, nir_imm_int(&b, 0), offset, .align_mul = 4, .write_mask = 1);
   nir_validate_shader(b.shader, "divergent boolean phi");

   struct lco_program program = {0};
   struct lco_binary binary = {0};
   char error[192] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) == LCO_SUCCESS, error);
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   for (unsigned i = 0; i < LCO_EVAL_LANES; ++i) {
      state.vgpr[0][i] = i;
      state.memory[i] = UINT32_MAX;
   }
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned i = 0; i < LCO_EVAL_LANES; ++i) {
      bool lower_half = i < LCO_EVAL_LANES / 2;
      expect(state.memory[i] == (!(i & 1) && lower_half),
             "each lane stores the boolean from the arm it executed");
   }
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* Keep every other scalar live over an LDS access.  The LG200 measurement
 * (tmp/lco-r5-mask-survive) says an LDS access leaves p0..p3 alone, so the
 * captured launch mask survives it: neither the participating lanes nor the
 * sum may change, and the pass must not add a save/restore pair. */
void
test_live_predicate_full_scalar_file(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index capture = lco_fixed(LCO_REG_SGPR, LCO_ABI_ORDINARY_SGPR_COUNT - 1);
   struct lco_index p0 = lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE);
   struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0), data = lco_fixed(LCO_REG_VGPR, 1);
   expect(lco_build_s_mov_b32(&b, capture, p0) &&
          lco_build_store_sm_b32(&b, data, addr) &&
          lco_build_s_mov_b32(&b, capture, lco_constant(0)),
          "capture the launch mask and reuse its scalar word");
   for (unsigned s = 0; s < capture.value; ++s)
      expect(lco_build_s_add_i32(&b, capture, capture, lco_fixed(LCO_REG_SGPR, s)),
             "accumulate each live scalar");
   expect(lco_build_v_mov_b32(&b, data, capture) &&
          lco_build_store_sm_b32(&b, data, addr) && lco_build_exit(&b),
          "publish the sum on participating lanes");
   char error[160] = {0};
   expect(lco_post_ra_simplify(&program, true, error, sizeof(error)), error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   const uint32_t launch = 0x55;
   state.mask[0] = launch;
   uint32_t sum = 0;
   for (unsigned s = 0; s < capture.value; ++s) {
      state.sgpr[s] = s + 1;
      sum += state.sgpr[s];
   }
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      state.vgpr[addr.value][lane] = lane * sizeof(uint32_t);
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
      expect(state.shared[lane] == ((launch & (1u << lane)) ? sum : 0),
             "only the original lanes publish the complete scalar sum");
   lco_program_finish(&program);
}

/* Selection requires a staged, aligned implicit argument block for dispatch geometry. */
void
test_compute_implicit_block_offset_contract(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO compute implicit block");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 4;
   b.shader->info.workgroup_size[2] = 1;

   /* The launch geometry reads the block.  Selection walks every instruction,
    * so the value needs no observable consumer (and compute has no global
    * store: lco_select_store_global accepts only vertex/fragment). */
   nir_load_num_workgroups(&b);

   struct lco_program program = {0};
   char error[160] = {0};

   /* An unstaged driver must be refused, not read as offset 0. */
   struct lco_compile_options unstaged = {0};
   unstaged.abi.cs_implicit_arg_offset = 0;
   unstaged.abi.cs_implicit_arg_staged = false;
   expect(lco_select_program(b.shader, &unstaged, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "compute implicit-argument block"),
          "an unstaged compute implicit block is refused");

   struct lco_compile_options bad_xfb = {0};
   bad_xfb.abi.xfb_payload_offset = 0x100;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_xfb, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED,
          "a vertex xfb payload is refused on compute");

   struct lco_compile_options bad_base = {0};
   bad_base.abi.cs_global_offset_staged = true;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_base, &program, error,
                             sizeof(error)) != LCO_SUCCESS,
          "a dispatch base without the implicit block is refused");

   struct lco_compile_options bad_align = {0};
   bad_align.abi.cs_implicit_arg_staged = true;
   bad_align.abi.cs_implicit_arg_offset = 0x52;
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &bad_align, &program, error,
                             sizeof(error)) != LCO_SUCCESS,
          "an unaligned implicit block offset is refused");

   for (unsigned i = 0; i < 3; ++i) {
      struct lco_compile_options options = lco_offline_options(0, i == 0);
      expect(options.abi.cs_implicit_arg_staged &&
             options.abi.cs_implicit_arg_offset == LOONGGPU_CS_IMPLICIT_ARG_OFFSET,
             "offline replay and Vulkan stage geometry after the same descriptor records");
      options.abi.cs_implicit_arg_offset += i * 16;

      memset(&program, 0, sizeof(program));
      memset(error, 0, sizeof(error));
      expect(lco_select_program(b.shader, &options, &program, error,
                                sizeof(error)) == LCO_SUCCESS,
             "a staged compute implicit block selects");

      lco_program_finish(&program);
   }

   ralloc_free(b.shader);
}

void
test_memory_predicate_effects(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder b = lco_builder_init(&program, lco_program_create_block(&program));
   expect(lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 30),
             lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE)),
          "capture the launch mask");
   expect(lco_build_load_s_buff_w1(&b, lco_fixed(LCO_REG_SGPR, 12),
             lco_fixed(LCO_REG_SGPR, 4), lco_fixed(LCO_REG_SGPR, 5),
             lco_fixed(LCO_REG_SGPR, 6), lco_fixed(LCO_REG_SGPR, 7),
             lco_constant(0)), "a buffer load");
   struct lco_instr *atomic = lco_instr_create(LCO_OPCODE_ATOMIC_V_FLAT_ADD_I32);
   expect(atomic &&
             lco_instr_set_def(atomic, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(atomic, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(atomic, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(atomic, 2, lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(atomic, 3, lco_fixed(LCO_REG_SGPR, 1)) &&
             lco_instr_set_src(atomic, 4, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_block_add_instr(b.block, atomic),
          "an atomic");
   expect(lco_build_store_sm_b32(&b, lco_fixed(LCO_REG_VGPR, 1),
             lco_fixed(LCO_REG_VGPR, 0)), "a shared store");
   expect(lco_build_s_mov_b32(&b, lco_fixed(LCO_REG_SGPR, 31),
             lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE)),
          "read the predicate back");
   for (size_t i = 0; i < b.block->instruction_count; ++i)
      expect(lco_instr_predicate_writes(b.block->instructions[i]) == 0,
             "memory accesses and reads of p0 preserve the predicate file");
   for (unsigned slot = 0; slot < LCO_PREDICATE_COUNT; ++slot) {
      struct lco_index scalar_mask = lco_fixed(LCO_REG_LANE_MASK, slot);
      struct lco_instr *copy = lco_build_s_mov_b32(&b, scalar_mask, lco_predicate(slot));
      expect(copy && lco_instr_predicate_reads(copy) == (1u << slot) &&
             lco_instr_predicate_writes(copy) == 0,
             "saving a predicate to a low SGPR preserves the predicate file");
   }
   struct lco_instr *write = lco_build_s_mov_b32(
      &b, lco_predicate(2), lco_fixed(LCO_REG_SGPR, 30));
   expect(write, "emit the explicit p2 write");
   expect(lco_instr_predicate_writes(write) == 4, "an explicit p2 write clobbers p2");
   expect(lco_build_exit(&b), "end the program");
   lco_program_finish(&program);
}
