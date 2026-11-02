/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Memory access selection tests. */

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
#include <stdlib.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

void
test_robust_ssbo_load_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO robust SSBO load");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *value = nir_load_ssbo(&b, 4, 32, nir_imm_int(&b, 0x40),
                                  nir_imm_int(&b, 0x1fc0), .align_mul = 4);
   nir_store_ssbo(&b, value, nir_imm_int(&b, 0x80), nir_imm_int(&b, 0),
                  .write_mask = 0xf, .align_mul = 4);

   const struct lco_compile_options options = {
      .target.robust_ssbo_access = true,
      .abi.cs_implicit_arg_staged = true,
      .abi.cs_implicit_arg_offset = 0x50,
      .validate_ir = true,
      .dump_ir = getenv("LCO_TEST_DUMP") != NULL,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select a robust out-of-range four-component SSBO load");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B32) == 4 &&
             count_program_opcode(&program, LCO_OPCODE_V_CMP_LG_I32) >= 8 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) >= 8,
          "robust vector load splits components, clamps every lane, and rebuilds predicates after loads");
   const struct lco_block *load_block = program.blocks[0];
   unsigned post_load_masks = 0;
   for (size_t i = 0; i < load_block->instruction_count; ++i) {
      if (load_block->instructions[i]->opcode != LCO_OPCODE_LOAD_V_BUFF_B32)
         continue;
      size_t cmp = i + 1;
      if (cmp < load_block->instruction_count &&
          load_block->instructions[cmp]->opcode == LCO_OPCODE_CHECK)
         ++cmp;
      const struct lco_instr *mask =
         cmp < load_block->instruction_count
            ? load_block->instructions[cmp]
            : NULL;
      const struct lco_instr *select =
         cmp + 1 < load_block->instruction_count
            ? load_block->instructions[cmp + 1]
            : NULL;
      if (mask && select && mask->opcode == LCO_OPCODE_V_CMP_LG_I32 &&
          select->opcode == LCO_OPCODE_V_SELECT_B32 &&
          lco_test_same_index(mask->defs[0], select->srcs[2]))
         ++post_load_masks;
   }
   expect(post_load_masks == 4,
          "each robust vector load rebuilds its predicate before the result select");
   dump_program("test_robust_ssbo_load_lowering", &program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile a robust out-of-range vector load through register allocation and packing");
   dump_binary("test_robust_ssbo_load_lowering.binary", &binary);
   lco_binary_finish(&binary);

   lco_program_finish(&program);
   ralloc_free(b.shader);
}

void
test_robust_ssbo_store_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO robust SSBO store");
   nir_def *address =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0), .range = 4);
   nir_def *value = nir_imm_ivec4(&b, 11, 22, 33, 44);
   nir_store_ssbo(&b, value, nir_imm_int(&b, 0x40), address,
                  .write_mask = 0xf, .align_mul = 4);

   const struct lco_compile_options robust_options = {
      .target.robust_ssbo_access = true,
   };
   struct lco_program robust = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &robust_options, &robust, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select an execution-masked robust SSBO store");
   expect(count_program_opcode(&robust, LCO_OPCODE_STORE_V_BUFF_B128) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_V_ADD_U32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_V_CMP_LT_U32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_V_SELECT_B32) == 2 &&
             count_program_opcode(&robust, LCO_OPCODE_V_NOT_B32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_V_AND_B32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_V_CMP_LG_I32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_S_AND_B32) == 1 &&
             count_program_opcode(&robust, LCO_OPCODE_S_MOV_B32) == 3,
          "robust store computes an overflow-safe complete byte range and masks p0");

   const struct lco_block *block = robust.blocks[0];
   size_t add_at = SIZE_MAX, bounds_at = SIZE_MAX, mask_at = SIZE_MAX;
   size_t store_at = SIZE_MAX, restore_at = SIZE_MAX;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_V_ADD_U32)
         add_at = i;
      else if (instr->opcode == LCO_OPCODE_V_CMP_LT_U32)
         bounds_at = i;
      else if (instr->opcode == LCO_OPCODE_S_AND_B32)
         mask_at = i;
      else if (instr->opcode == LCO_OPCODE_STORE_V_BUFF_B128)
         store_at = i;
      else if (store_at != SIZE_MAX && instr->opcode == LCO_OPCODE_S_MOV_B32)
         restore_at = i;
   }
   expect(add_at != SIZE_MAX && add_at + 1 < block->instruction_count &&
             block->instructions[add_at + 1]->opcode ==
                LCO_OPCODE_V_SELECT_B32 &&
             lco_test_same_index(block->instructions[add_at]->defs[1],
                                 block->instructions[add_at + 1]->srcs[2]),
          "carry lane mask is saved to a VGPR before another vector instruction");
   expect(bounds_at != SIZE_MAX && bounds_at + 1 < block->instruction_count &&
             block->instructions[bounds_at + 1]->opcode ==
                LCO_OPCODE_V_SELECT_B32 &&
             lco_test_same_index(block->instructions[bounds_at]->defs[0],
                                 block->instructions[bounds_at + 1]->srcs[2]),
          "descriptor bounds mask is saved to a VGPR before another vector instruction");

   const struct lco_instr *descriptor = NULL;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
          instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
          instr->srcs[2].value == 0x40) {
         descriptor = instr;
         break;
      }
   }
   expect(descriptor && bounds_at != SIZE_MAX &&
             lco_test_same_index(descriptor->defs[2],
                                 block->instructions[bounds_at]->srcs[1]),
          "robust SSBO range compares its last byte with descriptor word 2");
   expect(mask_at != SIZE_MAX && store_at == mask_at + 1 &&
             restore_at == store_at + 2 &&
             block->instructions[store_at + 1]->opcode == LCO_OPCODE_CHECK &&
             block->instructions[mask_at]->defs[0].kind == LCO_INDEX_FIXED &&
             block->instructions[mask_at]->defs[0].reg_class ==
                LCO_REG_LANE_MASK &&
             block->instructions[mask_at]->defs[0].value == 0x7c &&
             lco_test_same_index(block->instructions[restore_at]->srcs[0],
                                 block->instructions[mask_at - 2]->defs[0]),
          "robust store gates p0 only across the memory operation and wait");
   dump_program("test_robust_ssbo_store_lowering.robust", &robust);
   lco_program_finish(&robust);

   struct lco_program ordinary = {0};
   expect(lco_select_program(b.shader, NULL, &ordinary, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the same SSBO store without Vulkan robustness");
   expect(count_program_opcode(&ordinary, LCO_OPCODE_STORE_V_BUFF_B128) == 1 &&
             count_program_opcode(&ordinary, LCO_OPCODE_V_CMP_LT_U32) == 0 &&
             count_program_opcode(&ordinary, LCO_OPCODE_S_AND_B32) == 0 &&
             count_program_opcode(&ordinary, LCO_OPCODE_S_MOV_B32) == 1 &&
             program_entry_mask_capture(&ordinary),
          "ordinary SSBO stores retain their original instruction sequence");
   dump_program("test_robust_ssbo_store_lowering.ordinary", &ordinary);
   lco_program_finish(&ordinary);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &robust_options, &binary) ==
             LCO_SUCCESS,
          "compile a robust SSBO store through register allocation and packing");
   dump_binary("test_robust_ssbo_store_lowering.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_8bit_storage_memory_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 8-bit storage lowering");
   nir_def *ubo = nir_load_ubo(&b, 1, 8, nir_imm_int(&b, 0x40),
                               nir_imm_int(&b, 1), .align_mul = 1,
                               .range = 1);
   nir_def *ssbo = nir_load_ssbo(&b, 1, 8, nir_imm_int(&b, 0x40),
                                 nir_imm_int(&b, 3), .align_mul = 1);
   nir_store_ssbo(&b, ssbo, nir_imm_int(&b, 0x40), nir_imm_int(&b, 5),
                  .write_mask = 1, .align_mul = 1);
   nir_def *ubo32 = nir_u2u32(&b, ubo);
   nir_def *ssbo32 = nir_u2u32(&b, ssbo);
   nir_store_output(&b, nir_vec4(&b, ubo32, ssbo32, ubo32, ssbo32),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "8-bit storage status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS,
          "legalize 8-bit UBO/SSBO accesses to reviewed 32-bit operations");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_S_BUFF_W1) >= 1 &&
             /* The constant-offset 8-bit SSBO load takes the native sub-word
              * form.  The 8-bit store is deliberately NOT widened to
              * store_v_buff_b8 - its address semantics are not established - so
              * it keeps the flat compare-swap. */
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_U8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_BUFF_B32) >= 1 &&
             count_program_opcode(
                &program, LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_S_AND_B32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_S_ANDN2_B32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_CB) == 0 &&
             count_program_opcode(&program, LCO_OPCODE_CZB) == 2,
          "8-bit loads use the sub-word form and stores the exact flat CAS loops");
   dump_program("test_8bit_storage_memory_lowering.program", &program);
   lco_program_finish(&program);

   struct lco_binary binary;
   const enum lco_status full_status = lco_compile_shader_nir(b.shader, NULL, &binary);
   if (full_status != LCO_SUCCESS)
      fprintf(stderr, "8-bit full compile status=%d failure=%s error=%s\n",
              (int)full_status, lco_failure_reason_name(binary.failure),
              binary.error);
   expect(full_status == LCO_SUCCESS,
          "compile 8-bit storage shader through the complete LCO path");
   expect(binary.info.uses_ubo && binary.info.uses_ssbo,
          "8-bit storage lowering retains both descriptor resource classes");
   dump_binary("test_8bit_storage_memory_lowering.binary", &binary);
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_16bit_storage_memory_lowering(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO 16-bit storage lowering");
   nir_def *descriptor = nir_imm_int(&b, 0x40);
   nir_def *ubo_lo = nir_load_ubo(&b, 1, 16, descriptor,
                                  nir_imm_int(&b, 0), .align_mul = 2,
                                  .range = 2);
   nir_def *ubo_hi = nir_load_ubo(&b, 1, 16, descriptor,
                                  nir_imm_int(&b, 2), .align_mul = 2,
                                  .align_offset = 0, .range = 2);
   nir_def *dynamic = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, 8), .range = 4);
   dynamic = nir_iand_imm(&b, dynamic, 2);
   nir_def *ubo_dynamic = nir_load_ubo(
      &b, 1, 16, descriptor, dynamic, .align_mul = 2, .range = 2);
   nir_def *ssbo_lo = nir_load_ssbo(&b, 1, 16, descriptor,
                                    nir_imm_int(&b, 0), .align_mul = 2);
   nir_def *ssbo_hi = nir_load_ssbo(&b, 1, 16, descriptor,
                                    nir_imm_int(&b, 2), .align_mul = 2);
   nir_def *push_lo = nir_load_push_constant(
      &b, 1, 16, nir_imm_int(&b, 0), .range = 2);
   nir_def *push_hi = nir_load_push_constant(
      &b, 1, 16, nir_imm_int(&b, 2), .range = 2);

   nir_store_ssbo(&b, ubo_dynamic, descriptor, nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 2);
   nir_store_ssbo(&b, push_hi, descriptor, nir_imm_int(&b, 2),
                  .write_mask = 1, .align_mul = 2);

   nir_def *unsigned_sum = nir_iadd(
      &b, nir_u2u32(&b, ubo_lo),
      nir_iadd(&b, nir_u2u32(&b, ssbo_hi), nir_u2u32(&b, push_lo)));
   nir_def *signed_sum = nir_iadd(
      &b, nir_i2i32(&b, ubo_hi),
      nir_iadd(&b, nir_i2i32(&b, ssbo_lo), nir_i2i32(&b, push_hi)));
   nir_store_output(&b,
                    nir_vec4(&b, unsigned_sum, signed_sum,
                             nir_u2u32(&b, ubo_dynamic),
                             nir_i2i32(&b, push_hi)),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_int32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir(b.shader);
   const struct lco_compile_options ordinary_options = {
      .validate_ir = true,
   };
   struct lco_program ordinary = {0};
   char error[160] = {0};
   enum lco_status status = lco_select_program(
      b.shader, &ordinary_options, &ordinary, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "16-bit storage status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS,
          "select low/high, signed/unsigned, and dynamic 16-bit storage");
   const unsigned load_s32 =
      count_program_opcode(&ordinary, LCO_OPCODE_LOAD_S_BUFF_W1);
   const unsigned load_v32 =
      count_program_opcode(&ordinary, LCO_OPCODE_LOAD_V_BUFF_B32);
   const unsigned load_v16 =
      count_program_opcode(&ordinary, LCO_OPCODE_LOAD_V_BUFF_U16);
   const unsigned load_flat =
      count_program_opcode(&ordinary, LCO_OPCODE_LOAD_S_FLAT_W4);
   const unsigned store_v16 =
      count_program_opcode(&ordinary, LCO_OPCODE_STORE_V_BUFF_B16);
   const unsigned cas = count_program_opcode(
      &ordinary, LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B32);
   const unsigned sext =
      count_program_opcode(&ordinary, LCO_OPCODE_V_SEXT_I32_I16) +
      count_program_opcode(&ordinary, LCO_OPCODE_S_SEXT_I32_I16);
   if (load_s32 < 1 || load_v16 != 2 || load_flat < 1 || store_v16 != 2 ||
       cas != 0 || sext < 3) {
      fprintf(stderr,
              "16-bit native counts: s32=%u v32=%u v16=%u flat=%u st16=%u cas=%u sext=%u\n",
              load_s32, load_v32, load_v16, load_flat, store_v16, cas, sext);
   }
   expect(load_s32 >= 1 && load_v16 == 2 && load_flat >= 1 &&
             store_v16 == 2 && cas == 0 && sext >= 3,
          "aligned SSBO halfwords use native loads/stores while UBO and push accesses retain their fallbacks");

   const unsigned ordinary_bounds =
      count_program_opcode(&ordinary, LCO_OPCODE_V_CMP_LT_U32);
   lco_program_finish(&ordinary);

   const struct lco_compile_options robust_options = {
      .validate_ir = true,
      .target.robust_ssbo_access = true,
   };
   struct lco_program robust = {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(b.shader, &robust_options, &robust, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select robust 16-bit SSBO stores");
   expect(count_program_opcode(&robust, LCO_OPCODE_V_CMP_LT_U32) >=
             ordinary_bounds + 2 &&
             count_program_opcode(&robust,
                                  LCO_OPCODE_STORE_V_BUFF_B16) == 2 &&
             count_program_opcode(
                &robust, LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B32) == 0,
          "each robust native halfword store checks the original two-byte range");
   lco_program_finish(&robust);

   struct lco_binary binary;
   const enum lco_status robust_status =
      lco_compile_shader_nir(b.shader, &robust_options, &binary);
   if (robust_status != LCO_SUCCESS)
      fprintf(stderr, "robust 16-bit storage compile: status=%d %s\n",
              (int)robust_status, binary.error);
   expect(robust_status == LCO_SUCCESS,
          "compile robust 16-bit storage through mask lowering and packing");
   expect(binary.info.uses_ubo && binary.info.uses_ssbo,
          "16-bit storage retains UBO and SSBO resource metadata");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}


/* The bit-test elision: @ballot_relaxed feeds iand(mask, 1 << k), ine(that, 0)
 * and a b2b32 conversion.  A compare here writes SCC, which the dead-code pass
 * keeps, so the chain survives as four instructions per site (512 sites in
 * subgroupbroadcast_bvec4).  The selector extracts the bit once with s_bfe and
 * hands the 0/1 value to both the compare and the conversion, so neither is
 * emitted. */
void
test_bit_test_elision(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO ballot bit test");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *value = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0x40),
                                  nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *set = nir_ine(&b, value, nir_imm_int(&b, 0));
   nir_def *mask = nir_ballot(&b, 1, 32, set);
   nir_def *bit = nir_iand(&b, mask, nir_imm_int(&b, 4));
   nir_def *tested = nir_ine(&b, bit, nir_imm_int(&b, 0));
   nir_def *data = nir_b2i32(&b, tested);
   nir_store_ssbo(&b, data, nir_imm_int(&b, 0x80), nir_imm_int(&b, 0),
                  .write_mask = 1, .align_mul = 4);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, &options, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "bit test status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS, "select a ballot bit test");
   const unsigned bfe = count_program_opcode(&program, LCO_OPCODE_S_BFE_U32);
   const unsigned scalar_compare =
      count_program_opcode(&program, LCO_OPCODE_S_CMP_IMM_NE_I32);
   expect(bfe >= 1, "the ballot bit test extracts the bit with s_bfe");
   expect(scalar_compare == 0,
          "the elided bit test emits no SCC compare for iand(ballot, bit)");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile the ballot bit test through packing");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

/* The carry reuse: nir_lower_int64 turns a 64-bit add into
 * iadd / ult(sum, lhs) / b2i32 / iadd, so the compare recomputed the carry the
 * add had already produced.  The selector uses v_add_u32's carry-out instead of
 * emitting the compare. */
void
test_integer_add_carry_reuse(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO integer add carry");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *lhs = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0x40),
                                nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *rhs = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0x40),
                                nir_imm_int(&b, 4), .align_mul = 4);
   nir_def *sum = nir_iadd(&b, lhs, rhs);
   nir_def *carry = nir_ult(&b, sum, lhs);
   nir_def *high = nir_iadd(&b, rhs, nir_b2i32(&b, carry));
   nir_store_ssbo(&b, nir_vec2(&b, sum, high), nir_imm_int(&b, 0x80),
                  nir_imm_int(&b, 0), .write_mask = 0x3, .align_mul = 4);

   const struct lco_compile_options options = {
      .validate_ir = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, &options, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "carry reuse status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS, "select the integer add carry shape");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ADD_U32) >= 1,
          "the observed carry keeps the documented v_add_u32 form");
   expect(count_program_opcode(&program, LCO_OPCODE_V_CMP_LT_U32) == 0,
          "the carry compare is not emitted again");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, &options, &binary) == LCO_SUCCESS,
          "compile the integer add carry shape");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_read_first_invocation_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO first active invocation lowering");
   nir_def *frag_coord = nir_load_frag_coord(&b);
   nir_def *lane_value = nir_f2u32(&b, nir_channel(&b, frag_coord, 0));
   nir_def *first32 = nir_read_first_invocation(&b, lane_value);
   nir_def *first16 =
      nir_read_first_invocation(&b, nir_u2u16(&b, lane_value));
   nir_def *uniform16 = nir_read_first_invocation(
      &b, nir_imm_intN_t(&b, 0xffff, 16));
   nir_def *lane_bool = nir_ieq(&b, lane_value, nir_imm_int(&b, 0));
   nir_def *first_bool = nir_read_first_invocation(&b, lane_bool);
   nir_store_output(
      &b,
      nir_vec4(&b, first32, nir_u2u32(&b, first16),
               nir_u2u32(&b, uniform16), nir_b2i32(&b, first_bool)),
      nir_imm_int(&b, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "read-first status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS,
          "select 32-bit and 16-bit read_first_invocation values");
   expect(count_program_opcode(&program, LCO_OPCODE_V_FIRSTV2S_B32) == 3,
          "divergent 32-bit, 16-bit, and boolean values each use firstv2s");
   for (size_t block = 0; block < program.block_count; ++block) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[block]->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_FIRSTV2S_B32)
            continue;
         expect(instr->defs[0].reg_class == LCO_REG_SGPR &&
                   instr->srcs[0].reg_class == LCO_REG_VGPR,
                "read_first_invocation keeps the S5 SGPR-from-VGPR contract");
      }
   }
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile read_first_invocation through allocation and packing");
   unsigned first_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i)
      first_count +=
         (binary.code[i * 2 + 1] & UINT32_C(0xffffc000)) == 0x100ec000;
   expect(first_count == 3,
          "compiled 32-bit, 16-bit, and boolean reads retain firstv2s");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);
}

void
test_subgroup_permute_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO fragment subgroup permutation lowering");
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *frag_coord = nir_load_frag_coord(&b);
   nir_def *value = nir_f2u32(&b, nir_channel(&b, frag_coord, 0));
   nir_def *self = nir_read_invocation(&b, value, lane);
   nir_def *quarter = nir_shuffle(&b, value, nir_iand_imm(&b, lane, 3));
   nir_def *uniform = nir_read_invocation(&b, nir_imm_int(&b, 0x55), lane);
   nir_store_output(
      &b, nir_vec4(&b, lane, self, quarter, uniform), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = FRAG_RESULT_COLOR);

   struct lco_program program = {0};
   char error[160] = {0};
   enum lco_status status =
      lco_select_program(b.shader, NULL, &program, error, sizeof(error));
   if (status != LCO_SUCCESS)
      fprintf(stderr, "subgroup-permute status=%d error=%s\n", status, error);
   expect(status == LCO_SUCCESS,
          "select fragment lane id, read_invocation, and shuffle");
   expect(count_program_opcode(&program, LCO_OPCODE_V_THREADID_U32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_V_BPERM_SM_B32) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_SLL_B32) == 2,
          "subgroup operations use one lane id and byte-addressed gathers");
   expect(count_program_opcode(&program, LCO_OPCODE_V_PERM_SM_B32) == 0,
          "subgroup reads do not use the scatter permutation form");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile fragment subgroup permutations through packing");
   unsigned thread_count = 0, gather_count = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t lo = binary.code[i * 2];
      const uint32_t hi = binary.code[i * 2 + 1];
      thread_count += (lo & UINT32_C(0x00ffffff)) == 0x00000066 &&
                      hi == 0x100f0008;
      gather_count += (hi & UINT32_C(0xfffc0000)) == 0x20bc0000;
   }
   if (thread_count != 1 || gather_count != 2) {
      fprintf(stderr, "subgroup binary counts: thread=%u gather=%u\n",
              thread_count, gather_count);
      for (size_t i = 0; i < binary.instruction_count; ++i)
         fprintf(stderr, "subgroup code[%zu]=%08x/%08x\n", i,
                 binary.code[i * 2], binary.code[i * 2 + 1]);
   }
   expect(thread_count == 1 && gather_count == 2,
          "compiled subgroup binary retains exact threadid and bperm tuples");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder vs = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options,
      "LCO unproved vertex subgroup permutation gate");
   nir_def *vs_lane = nir_load_subgroup_invocation(&vs);
   (void)nir_read_invocation(&vs, nir_imm_int(&vs, 1), vs_lane);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(vs.shader, NULL, &program, error, sizeof(error)) ==
             LCO_ERROR_UNSUPPORTED &&
             strstr(error, "fragment") != NULL,
          "unproved vertex subgroup permutation stays fail-closed");
   lco_program_finish(&program);
   ralloc_free(vs.shader);
}

void
test_vulkan_indirect_descriptor_handles(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO Vulkan indirect descriptor handles");
   const uint32_t last_handle =
      (3u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) |
      (3071u * 0x40u);
   nir_def *constant = nir_load_ssbo(
      &b, 1, 32, nir_imm_int(&b, last_handle), nir_imm_int(&b, 0),
      .align_mul = 4);
   nir_def *dynamic_handle =
      nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0));
   nir_def *dynamic = nir_load_ssbo(&b, 1, 32, dynamic_handle,
                                    nir_imm_int(&b, 0), .align_mul = 4);
   nir_def *private = nir_load_ssbo(
      &b, 1, 32,
      nir_imm_int(&b, LCO_ABI_ADVANCED_BLEND_DESCRIPTOR_HANDLE),
      nir_imm_int(&b, 0), .align_mul = 4);
   const uint32_t set3_ubo_handle =
      (3u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT) | 0x80u;
   nir_def *ubo = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, set3_ubo_handle), nir_imm_int(&b, 0),
      .align_mul = 4, .range = 4);
   nir_def *sum = nir_iadd(
      &b, nir_iadd(&b, nir_iadd(&b, constant, dynamic), private), ubo);
   nir_store_output(&b, nir_vec4(&b, sum, sum, sum, sum),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   const struct lco_compile_options options = {
      .frontend.vulkan_descriptor_handles_are_indirect = true,
   };
   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select Vulkan indirect descriptor handles");
   bool found_set3_pointer = false;
   bool found_private_pointer = false;
   bool found_last_descriptor = false;
   for (size_t block = 0; block < program.block_count; block++) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr =
            program.blocks[block]->instructions[i];
         if (instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
             instr->srcs[2].kind == LCO_INDEX_CONSTANT) {
            found_set3_pointer |=
               instr->srcs[0].kind == LCO_INDEX_FIXED &&
               instr->srcs[0].value == LCO_ABI_FS_RESOURCE_ROOT_LO &&
               instr->srcs[2].value ==
                  3u * LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE;
            found_private_pointer |=
               instr->srcs[0].kind == LCO_INDEX_FIXED &&
               instr->srcs[0].value == LCO_ABI_FS_RESOURCE_ROOT_LO &&
               instr->srcs[2].value ==
                  LCO_ABI_ADVANCED_BLEND_POINTER_OFFSET;
         }
         if (instr->opcode == LCO_OPCODE_S_ADD_IMM_I32)
            found_last_descriptor |=
               (instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
                instr->srcs[0].value == 3071u * 0x40u) ||
               (instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
                instr->srcs[1].value == 3071u * 0x40u);
      }
   }
   expect(found_set3_pointer && found_private_pointer &&
             found_last_descriptor,
          "constant Vulkan handles keep set 3 separate from the private root");
   expect(count_program_opcode(&program, LCO_OPCODE_S_SRL_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_S_AND_IMM_B32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_S_MUL_IMM_I32) >= 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W4) >= 7,
          "dynamic and high-set Vulkan handles resolve descriptor roots");
   lco_program_finish(&program);

   struct lco_binary binary;
   enum lco_status status = lco_compile_shader_nir(b.shader, &options,
                                                   &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "indirect descriptor compile failed at %u: %s\n",
              binary.completed_stage, binary.error);
   expect(status == LCO_SUCCESS,
          "compile indirect descriptor handles through tuple-aware RA");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder sampled = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO Vulkan set-1 sampled image handle");
   const uint32_t set1_handle = 1u << LCO_ABI_VK_DESCRIPTOR_SET_SHIFT;
   nir_def *sample = nir_build_tex(
      &sampled, nir_texop_tex, .coord = nir_imm_vec2(&sampled, 0.25f, 0.75f),
      .dim = GLSL_SAMPLER_DIM_2D,
      .texture_handle = nir_imm_int(&sampled, set1_handle),
      .sampler_handle = nir_imm_int(&sampled, set1_handle),
      .dest_type = nir_type_float32);
   nir_store_output(&sampled, sample, nir_imm_int(&sampled, 0),
                    .write_mask = 0xf, .src_type = nir_type_float32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   lco_preprocess_nir_with_sample_v_flip(sampled.shader, false, 0, true);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(sampled.shader, &options, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          error[0] ? error : "select Vulkan set-1 sampled image handle");
   unsigned set1_pointer_loads = 0;
   for (size_t block = 0; block < program.block_count; block++) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr =
            program.blocks[block]->instructions[i];
         set1_pointer_loads +=
            instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4 &&
            instr->srcs[0].kind == LCO_INDEX_FIXED &&
            instr->srcs[0].value == LCO_ABI_FS_RESOURCE_ROOT_LO &&
            instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[2].value == LCO_ABI_VK_DESCRIPTOR_POINTER_STRIDE;
      }
   }
   bool found_plain_coordinates = false;
   for (size_t block = 0; block < program.block_count; block++) {
      for (size_t i = 0; i < program.blocks[block]->instruction_count; i++) {
         const struct lco_instr *instr =
            program.blocks[block]->instructions[i];
         found_plain_coordinates |=
            instr->opcode == LCO_OPCODE_P_PARALLELCOPY3 &&
            instr->srcs[0].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[0].value == fui(0.25f) &&
            instr->srcs[1].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[1].value == fui(0.75f) &&
            instr->srcs[2].kind == LCO_INDEX_CONSTANT &&
            instr->srcs[2].value == 0;
      }
   }
   expect(set1_pointer_loads == 2 && found_plain_coordinates &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_S_FLAT_W8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_SAMP) == 1,
          "Vulkan sampling preserves coordinates and resolves the set-1 "
          "pointer");
   lco_program_finish(&program);

   status = lco_compile_shader_nir(sampled.shader, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "indirect sampled-image compile failed at %u: %s\n",
              binary.completed_stage, binary.error);
   expect(status == LCO_SUCCESS,
          "compile set-1 sampled image through tuple-aware RA");
   lco_binary_finish(&binary);
   ralloc_free(sampled.shader);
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
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)) &&
             strstr(error, "A5 hazard") != NULL,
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
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)) &&
             strstr(error, "A5 hazard") != NULL,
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

void
test_global_memory_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO physical-storage global loads and stores");
   nir_def *address = nir_imm_int64(&b, UINT64_C(0x1234567800001000));

   nir_def *load8 = nir_load_global(&b, 1, 8, address, .align_mul = 1);
   nir_def *load16 = nir_load_global(&b, 1, 16, address, .align_mul = 2);
   nir_def *load32 = nir_load_global(&b, 1, 32, address, .align_mul = 4);
   nir_def *load64 = nir_load_global(&b, 2, 32, address, .align_mul = 8);
   nir_def *load96 = nir_load_global(&b, 3, 32, address, .align_mul = 16);
   nir_def *load128 = nir_load_global(&b, 4, 32, address, .align_mul = 16);
   nir_def *load_i64 = nir_load_global(&b, 1, 64, address, .align_mul = 8);

   nir_def *sink = nir_u2u32(&b, load8);
   sink = nir_ixor(&b, sink, nir_u2u32(&b, load16));
   sink = nir_ixor(&b, sink, load32);
   sink = nir_ixor(&b, sink, nir_channel(&b, load64, 1));
   sink = nir_ixor(&b, sink, nir_channel(&b, load96, 2));
   sink = nir_ixor(&b, sink, nir_channel(&b, load128, 3));
   sink = nir_ixor(&b, sink, nir_u2u32(&b, load_i64));
   nir_store_output(&b, nir_vec4(&b, sink, sink, sink, sink),
                    nir_imm_int(&b, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);

   nir_store_global(&b, nir_imm_intN_t(&b, 0x5a, 8), address,
                    .write_mask = 0x1, .align_mul = 1);
   nir_store_global(&b, nir_imm_intN_t(&b, 0x1234, 16), address,
                    .write_mask = 0x1, .align_mul = 2);
   nir_store_global(&b, nir_imm_int(&b, 1), address,
                    .write_mask = 0x1, .align_mul = 4);
   nir_store_global(&b, nir_imm_ivec2(&b, 1, 2), address,
                    .write_mask = 0x3, .align_mul = 8);
   nir_store_global(&b, nir_imm_ivec3(&b, 1, 2, 3), address,
                    .write_mask = 0x7, .align_mul = 16);
   nir_store_global(&b, nir_imm_ivec4(&b, 1, 2, 3, 4), address,
                    .write_mask = 0xf, .align_mul = 16);
   nir_store_global(&b, nir_imm_ivec4(&b, 5, 6, 7, 8), address,
                    .write_mask = 0x5, .align_mul = 4);
   nir_store_global(&b, nir_imm_int64(&b, UINT64_C(0x1122334455667788)),
                    address, .write_mask = 0x1, .align_mul = 8);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select PhysicalStorageBuffer global load/store widths");
   expect(count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_U8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_U16) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_B32) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_B64) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_B96) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_LOAD_V_FLAT_B128) == 1,
          "global loads choose every exact S5 flat width");
   expect(count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B8) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B16) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B32) == 3 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B64) == 2 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B96) == 1 &&
             count_program_opcode(&program, LCO_OPCODE_STORE_V_FLAT_B128) == 1,
          "global stores choose every exact S5 flat width and sparse mask");
   expect(count_program_opcode(&program, LCO_OPCODE_V_ADD_U32) >= 2 &&
             count_program_opcode(&program, LCO_OPCODE_V_SELECT_B32) >= 1 &&
             program.uses_ssbo,
          "wide global access propagates 64-bit address carry and memory metadata");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS &&
             binary.info.uses_ssbo,
          "compile and pack PhysicalStorageBuffer global loads/stores");
   unsigned flat_loads = 0, flat_stores = 0;
   for (size_t i = 0; i < binary.instruction_count; ++i) {
      const uint32_t hi = binary.code[i * 2 + 1];
      const uint32_t opcode = hi & 0xfffc0000;
      flat_loads += opcode >= 0x70680000 && opcode <= 0x70840000;
      flat_stores += opcode >= 0x70880000 && opcode <= 0x709c0000;
   }
   if (flat_loads != 7 || flat_stores != 9) {
      fprintf(stderr, "global flat code counts: load=%u store=%u\n",
              flat_loads, flat_stores);
      for (size_t i = 0; i < binary.instruction_count; ++i) {
         const uint32_t lo = binary.code[i * 2];
         const uint32_t hi = binary.code[i * 2 + 1];
         if ((hi & 0xf0000000) == 0x70000000)
            fprintf(stderr, "global code[%zu] = %08x %08x\n", i, lo, hi);
      }
   }
   expect(flat_loads == 7 && flat_stores == 9,
          "packed global memory instructions retain the 0x70 S5 carrier");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder unaligned = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO unaligned physical-storage access splitting");
   nir_def *unaligned_address =
      nir_imm_int64(&unaligned, UINT64_C(0x1234567800001001));
   nir_def *unaligned_value = nir_load_global(
      &unaligned, 1, 32, unaligned_address, .align_mul = 1);
   nir_store_global(&unaligned, unaligned_value, unaligned_address,
                    .write_mask = 0x1, .align_mul = 1);
   nir_store_output(&unaligned,
                    nir_vec4(&unaligned, unaligned_value, unaligned_value,
                             unaligned_value, unaligned_value),
                    nir_imm_int(&unaligned, 0), .write_mask = 0xf,
                    .src_type = nir_type_uint32,
                    .io_semantics.location = FRAG_RESULT_COLOR);
   lco_preprocess_nir(unaligned.shader);

   struct lco_program unaligned_program = {0};
   memset(error, 0, sizeof(error));
   expect(lco_select_program(unaligned.shader, NULL, &unaligned_program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select unaligned global memory after S5-width lowering");
   expect(count_program_opcode(&unaligned_program,
                               LCO_OPCODE_LOAD_V_FLAT_U8) == 4 &&
             count_program_opcode(&unaligned_program,
                                  LCO_OPCODE_STORE_V_FLAT_B8) == 4 &&
             count_program_opcode(&unaligned_program,
                                  LCO_OPCODE_LOAD_V_FLAT_B32) == 0 &&
             count_program_opcode(&unaligned_program,
                                  LCO_OPCODE_STORE_V_FLAT_B32) == 0,
          "unaligned dword global access splits into exact byte operations");
   lco_program_finish(&unaligned_program);
   expect(lco_compile_shader_nir(unaligned.shader, NULL, &binary) ==
             LCO_SUCCESS,
          "compile unaligned PhysicalStorageBuffer load/store");
   lco_binary_finish(&binary);
   ralloc_free(unaligned.shader);
}

void
test_global_atomic_isel(void)
{
   /* nir_lower_ssbo.c turns a VK_KHR_buffer_device_address atomic into
    * nir_intrinsic_global_atomic over the absolute pointer.  Without a
    * selector for it every such shader fails pipeline creation with "NIR
    * intrinsic global_atomic is not implemented"; it rides the same format-7
    * flat tuple as the SSBO form. */
   static const nir_atomic_op operations[] = {
      nir_atomic_op_iadd,     nir_atomic_op_isub,
      nir_atomic_op_iand,     nir_atomic_op_ior,
      nir_atomic_op_ixor,     nir_atomic_op_xchg,
      nir_atomic_op_imin,     nir_atomic_op_umin,
      nir_atomic_op_imax,     nir_atomic_op_umax,
      nir_atomic_op_inc_wrap, nir_atomic_op_dec_wrap,
      nir_atomic_op_cmpxchg,
   };
   static const enum lco_opcode expected_32[] = {
      LCO_OPCODE_ATOMIC_V_FLAT_ADD_I32,
      LCO_OPCODE_ATOMIC_V_FLAT_SUB_I32,
      LCO_OPCODE_ATOMIC_V_FLAT_AND_B32,
      LCO_OPCODE_ATOMIC_V_FLAT_OR_B32,
      LCO_OPCODE_ATOMIC_V_FLAT_XOR_B32,
      LCO_OPCODE_ATOMIC_V_FLAT_SWAP_B32,
      LCO_OPCODE_ATOMIC_V_FLAT_MIN_I32,
      LCO_OPCODE_ATOMIC_V_FLAT_MIN_U32,
      LCO_OPCODE_ATOMIC_V_FLAT_MAX_I32,
      LCO_OPCODE_ATOMIC_V_FLAT_MAX_U32,
      LCO_OPCODE_ATOMIC_V_FLAT_INC_U32,
      LCO_OPCODE_ATOMIC_V_FLAT_DEC_U32,
      LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B32,
   };
   static const enum lco_opcode expected_64[] = {
      LCO_OPCODE_ATOMIC_V_FLAT_ADD_I64,
      LCO_OPCODE_ATOMIC_V_FLAT_SUB_I64,
      LCO_OPCODE_ATOMIC_V_FLAT_AND_B64,
      LCO_OPCODE_ATOMIC_V_FLAT_OR_B64,
      LCO_OPCODE_ATOMIC_V_FLAT_XOR_B64,
      LCO_OPCODE_ATOMIC_V_FLAT_SWAP_B64,
      LCO_OPCODE_ATOMIC_V_FLAT_MIN_I64,
      LCO_OPCODE_ATOMIC_V_FLAT_MIN_U64,
      LCO_OPCODE_ATOMIC_V_FLAT_MAX_I64,
      LCO_OPCODE_ATOMIC_V_FLAT_MAX_U64,
      LCO_OPCODE_ATOMIC_V_FLAT_INC_U64,
      LCO_OPCODE_ATOMIC_V_FLAT_DEC_U64,
      LCO_OPCODE_ATOMIC_V_FLAT_CMPSWAP_B64,
   };
   static_assert(ARRAY_SIZE(operations) == ARRAY_SIZE(expected_32));
   static_assert(ARRAY_SIZE(operations) == ARRAY_SIZE(expected_64));

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options,
      "LCO PhysicalStorageBuffer atomics");
   nir_def *address = nir_imm_int64(&b, UINT64_C(0x1234567800001000));
   for (unsigned i = 0; i < ARRAY_SIZE(operations); ++i) {
      if (operations[i] == nir_atomic_op_cmpxchg) {
         (void)nir_global_atomic_swap(&b, 32, address, nir_imm_int(&b, 5),
                                      nir_imm_int(&b, 9),
                                      .atomic_op = operations[i]);
         (void)nir_global_atomic_swap(&b, 64, address, nir_imm_int64(&b, 5),
                                      nir_imm_int64(&b, 9),
                                      .atomic_op = operations[i]);
      } else {
         (void)nir_global_atomic(&b, 32, address, nir_imm_int(&b, 3),
                                 .atomic_op = operations[i]);
         (void)nir_global_atomic(&b, 64, address, nir_imm_int64(&b, 3),
                                 .atomic_op = operations[i]);
      }
   }

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select every reviewed 32/64-bit PhysicalStorageBuffer atomic");
   for (unsigned i = 0; i < ARRAY_SIZE(operations); ++i) {
      expect(count_program_opcode(&program, expected_32[i]) == 1,
             "global 32-bit atomic selects its exact flat opcode");
      expect(count_program_opcode(&program, expected_64[i]) == 1,
             "global 64-bit atomic selects its exact flat opcode");
   }
   expect(program.uses_ssbo,
          "global atomics retain the absolute flat resource metadata");
   lco_program_finish(&program);

   struct lco_binary binary;
   expect(lco_compile_shader_nir(b.shader, NULL, &binary) == LCO_SUCCESS,
          "compile and pack every reviewed PhysicalStorageBuffer atomic");
   lco_binary_finish(&binary);
   ralloc_free(b.shader);

   nir_builder narrow = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO global atomic gate");
   (void)nir_global_atomic(&narrow, 16, nir_imm_int64(&narrow, 0x1000),
                           nir_imm_intN_t(&narrow, 1, 16),
                           .atomic_op = nir_atomic_op_iadd);
   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(narrow.shader, NULL, &program, error,
                             sizeof(error)) == LCO_ERROR_UNSUPPORTED &&
             strstr(error, "one 32/64-bit result") != NULL,
          "sub-dword global atomics remain fail-closed");
   lco_program_finish(&program);
   ralloc_free(narrow.shader);
}

void
test_scratch_spill_primitive(void)
{
   nir_shader *spilled = build_scratch_spill_fixture();
   setenv("LOONG_SCRATCH_SPILL", "4", 1);
   lco_preprocess_nir(spilled);
   unsetenv("LOONG_SCRATCH_SPILL");
   expect(spilled->scratch_size >= 4,
          "A2: the scratch spiller reserves a slot for a twice-used value");
   ralloc_free(spilled);

   nir_shader *plain = build_scratch_spill_fixture();
   lco_preprocess_nir(plain);
   expect(plain->scratch_size == 0,
          "A2: without the flag the scratch spiller is a no-op");
   ralloc_free(plain);
}

void
test_scratch_spill_retry(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      /* Exercise the post-RA retry itself; the pre-selection spiller would
       * otherwise make this shader fit on the first attempt. */
      .disable_pre_scratch_spill = true,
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
             strstr(refused.error, "register file exhausted") != NULL,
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
   expect(retried_status == LCO_SUCCESS && retried.info.scratch_size > 0,
          "A2: the retry spills to scratch and compiles the pressure shader");
   if (getenv("LCO_TIME_STAGES"))
      fprintf(stderr, "A2 retry: %zu instructions, scratch=%u bytes\n",
              retried.instruction_count, retried.info.scratch_size);
   lco_binary_finish(&retried);
   ralloc_free(retried_nir);
   unsetenv("LCO_RA_IR_SPILL");
}

/* The spiller runs before the first selection, so the pressure shader
 * fits without the post-RA retry.  disable_scratch_retry makes that claim
 * testable: if the first attempt still needed the retry, the compile would
 * fail here.  The control with LOONG_SCRATCH_SPILL=0 shows the successful
 * path is the spiller, not a changed register budget. */
void
test_scratch_spill_budget(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      .disable_pre_scratch_spill = true,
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
             binary.failure == LCO_FAILURE_SCRATCH_BUDGET &&
             strstr(binary.error, "scratch spill budget") != NULL,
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
   unsetenv("LOONG_SCRATCH_SPILL");

   nir_shader *plain_nir = build_vgpr_pressure_nir();
   struct lco_binary plain = {0};
   expect(lco_compile_shader_nir(plain_nir, &options, &plain) == LCO_SUCCESS,
          "the pressure shader compiles without a scratch byte budget");
   expect(plain.info.scratch_size > 0,
          "the pressure shader really does use scratch");
   const uint32_t used = plain.info.scratch_size;
   lco_binary_finish(&plain);
   ralloc_free(plain_nir);
   if (!used)
      return;

   struct lco_compile_options tight = options;
   tight.scratch_bytes_budget = used - 1;
   nir_shader *tight_nir = build_vgpr_pressure_nir();
   struct lco_binary refused = {0};
   const enum lco_status status =
      lco_compile_shader_nir(tight_nir, &tight, &refused);
   expect(status != LCO_SUCCESS &&
             refused.failure == LCO_FAILURE_SCRATCH_BUDGET &&
             strstr(refused.error, "byte budget") != NULL,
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
}
void
test_scratch_spill_pre_ra(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      .disable_scratch_retry = true,
   };

   nir_shader *pressure = build_vgpr_pressure_nir();
   struct lco_binary binary = {0};
   enum lco_status status = lco_compile_shader_nir(pressure, &options, &binary);
   if (status != LCO_SUCCESS)
      fprintf(stderr, "P2-5 pre-RA status %d: %s\n", (int)status,
              binary.error);
   expect(status == LCO_SUCCESS && binary.info.scratch_size > 0,
          "P2-5: the pre-selection spiller makes the first attempt fit");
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
             strstr(binary.error, "register file exhausted") != NULL,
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
}

/* Multi-block control: the 260 values are used only inside one arm of
 * an if.  The estimator must see them live across the branch (CFG live_out),
 * not by textual position, and spill them before the first selection. */
void
test_scratch_spill_pre_ra_branched(void)
{
   const struct lco_compile_options options = {
      .validate_ir = true,
      .abi.cs_push_constant_staged = true,
      .abi.cs_implicit_arg_staged = true,
      .disable_scratch_retry = true,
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
             strstr(binary.error, "register file exhausted") != NULL,
          "P2-5: the branched shader is refused when the spiller is off");
   lco_binary_finish(&binary);
   ralloc_free(pressure);
   unsetenv("LOONG_SCRATCH_SPILL");
   unsetenv("LCO_RA_IR_SPILL");
}

/* lco_merge_ubo_vec4_loads keeps the union of the merged loads' access
 * qualifiers: keeping only the first load's silently drops CAN_REORDER /
 * NON_UNIFORM / VOLATILE on the others. */
void
test_ubo_merge_access_union(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO ubo merge access");
   nir_def *desc = nir_imm_int(&b, 0);

   /* Only a window whose four components are all loaded is merged, so
    * the union test needs all four.  The first carries CAN_REORDER, the rest
    * NON_UNIFORM, so the merged load must show both. */
   for (unsigned c = 0; c < 4; ++c) {
      nir_intrinsic_instr *load =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_ubo);
      load->num_components = 1;
      nir_def_init(&load->instr, &load->def, 1, 32);
      load->src[0] = nir_src_for_ssa(desc);
      load->src[1] = nir_src_for_ssa(nir_imm_int(&b, (int)(c * 4)));
      nir_intrinsic_set_access(load,
                               c == 0 ? ACCESS_CAN_REORDER
                                      : ACCESS_NON_UNIFORM);
      nir_builder_instr_insert(&b, &load->instr);
   }

   lco_merge_ubo_vec4_loads(b.shader);

   bool found = false;
   unsigned access = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic == nir_intrinsic_load_ubo_vec4) {
            found = true;
            access = nir_intrinsic_access(intrin);
         }
      }
   }
   expect(found, "N16: the UBO merge produced a vec4 load");
   expect((access & ACCESS_CAN_REORDER) != 0 &&
             (access & ACCESS_NON_UNIFORM) != 0,
          "N16: the merged vec4 load keeps both members' access qualifiers");
   ralloc_free(b.shader);
}

/* A window with fewer than four loaded components is left alone.  The
 * merge rewrites a partial window into a full 16-byte vec4 read, which
 * touches up to 12 bytes the shader never asked for; that is undefined when
 * robust buffer access is off and the descriptor range ends inside the
 * window. */
void
test_ubo_merge_partial_window(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO ubo merge partial");
   nir_def *desc = nir_imm_int(&b, 0);

   for (unsigned c = 0; c < 2; ++c) {
      nir_intrinsic_instr *load =
         nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_ubo);
      load->num_components = 1;
      nir_def_init(&load->instr, &load->def, 1, 32);
      load->src[0] = nir_src_for_ssa(desc);
      load->src[1] = nir_src_for_ssa(nir_imm_int(&b, (int)(c * 4)));
      nir_builder_instr_insert(&b, &load->instr);
   }

   lco_merge_ubo_vec4_loads(b.shader);

   bool merged = false;
   unsigned scalar_loads = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic == nir_intrinsic_load_ubo_vec4)
            merged = true;
         else if (intrin->intrinsic == nir_intrinsic_load_ubo)
            ++scalar_loads;
      }
   }
   expect(!merged,
          "N16: a partial UBO window is not promoted to a 16-byte read");
   expect(scalar_loads == 2,
          "N16: the partial window keeps both scalar loads");
   ralloc_free(b.shader);
}

/* The split half: the per-component scalars the 64-bit UBO splitter creates
 * must keep the original load's access qualifiers. */
void
test_split_wide_ubo_keeps_access(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &lco_nir_options, "LCO split wide ubo access");
   nir_intrinsic_instr *load =
      nir_intrinsic_instr_create(b.shader, nir_intrinsic_load_ubo);
   load->num_components = 2;
   nir_def_init(&load->instr, &load->def, 2, 64);
   load->src[0] = nir_src_for_ssa(nir_imm_int(&b, 0));
   load->src[1] = nir_src_for_ssa(nir_imm_int(&b, 0));
   nir_intrinsic_set_access(load, ACCESS_CAN_REORDER);
   nir_builder_instr_insert(&b, &load->instr);

   nir_builder sb = nir_builder_create(b.impl);
   lco_split_wide_ubo_loads(&sb, &load->instr, NULL);

   unsigned scalars = 0, with_access = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic != nir_intrinsic_load_ubo ||
             intrin->def.bit_size != 64 || intrin->def.num_components != 1)
            continue;
         ++scalars;
         if (nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER)
            ++with_access;
      }
   }
   expect(scalars == 2, "the wide UBO load split into two scalars");
   expect(with_access == 2, "N16: the split scalars keep the load's access");
   ralloc_free(b.shader);
}
/* A shared store inside a divergent arm is followed by a wait before the
 * branch, so a load in the merge block cannot read a value the store has not
 * made visible yet. */
void
test_lds_store_in_both_arms_waits(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO LDS arm waits");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16;
   nir_def *lane = nir_load_subgroup_invocation(&b);
   nir_def *x = nir_iadd_imm(&b, lane, 5);
   nir_push_if(&b, nir_ine_imm(&b, lane, 0));
   nir_store_shared(&b, x, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   nir_push_else(&b, NULL);
   nir_store_shared(&b, nir_imm_int(&b, 1), nir_imm_int(&b, 0),
                    .align_mul = 4, .align_offset = 0);
   nir_pop_if(&b, NULL);
   nir_def *a = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                .align_mul = 4, .align_offset = 0);
   nir_store_shared(&b, nir_iadd(&b, a, lane), nir_imm_int(&b, 4),
                    .align_mul = 4, .align_offset = 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the divergent LDS store shader");
   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile the divergent LDS store shader");
   unsigned stores = 0;
   bool missing_wait = false;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      const struct lco_block *block = program.blocks[blk];
      size_t last_store = SIZE_MAX;
      bool waited = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const enum lco_opcode op = block->instructions[i]->opcode;
         if (op == LCO_OPCODE_STORE_SM_B32) {
            ++stores;
            last_store = i;
            waited = false;
         } else if (op == LCO_OPCODE_CHECK && last_store != SIZE_MAX)
            waited = true;
      }
      if (last_store != SIZE_MAX && !waited)
         missing_wait = true;
   }
   expect(stores >= 2,
          "the divergent LDS probe stores in both arms");
   expect(!missing_wait,
          "each block that stores to shared keeps a wait after the last store");
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}

/* A shared store and a later shared load keep a wait between them.  The wait is
 * emitted right after the store even when the store's source stays live and
 * independent work sits in between, so the load cannot read a value the store
 * has not made visible yet. */
void
test_lds_store_load_keeps_a_wait(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &lco_nir_options, "LCO LDS store load wait");
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.shared_size = 16;
   nir_def *x = nir_iadd(&b, nir_load_subgroup_invocation(&b),
                         nir_imm_int(&b, 1));
   nir_store_shared(&b, x, nir_imm_int(&b, 0), .align_mul = 4,
                    .align_offset = 0);
   /* Keep x live and put independent work between the store and the load. */
   nir_def *y = nir_iadd(&b, x, nir_imm_int(&b, 3));
   nir_def *z = nir_load_shared(&b, 1, 32, nir_imm_int(&b, 0),
                                .align_mul = 4, .align_offset = 0);
   nir_store_shared(&b, nir_iadd(&b, nir_iadd(&b, z, y), x),
                    nir_imm_int(&b, 4), .align_mul = 4, .align_offset = 0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
             LCO_SUCCESS,
          "select the LDS store/load shader");
   const struct lco_compile_options options = { .validate_ir = true };
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, &options, &binary) == LCO_SUCCESS,
          "compile the LDS store/load shader");
   bool saw_pair = false, missing_wait = false;
   for (size_t blk = 0; blk < program.block_count; ++blk) {
      const struct lco_block *block = program.blocks[blk];
      bool store_pending = false, waited = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const enum lco_opcode op = block->instructions[i]->opcode;
         if (op == LCO_OPCODE_STORE_SM_B32) {
            store_pending = true;
            waited = false;
         } else if (op == LCO_OPCODE_CHECK) {
            waited = true;
         } else if (op == LCO_OPCODE_LOAD_SM_B32 && store_pending) {
            saw_pair = true;
            if (!waited)
               missing_wait = true;
            store_pending = false;
         }
      }
   }
   expect(saw_pair,
          "the LDS probe keeps a store and a later load in one block");
   expect(!missing_wait,
          "a shared load after a shared store keeps a wait between them");
   dump_program("test_lds_store_load_keeps_a_wait.program", &program);
   lco_binary_finish(&binary);
   lco_program_finish(&program);
   ralloc_free(b.shader);
}
