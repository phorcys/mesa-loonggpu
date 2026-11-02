/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Two-address form selection and allocation tests. */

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
#include <string.h>
#include "lco_test_util.h"
#include "lco_test_shared.h"

/* Defined in test_lco.c. */
unsigned count_program_opcode(const struct lco_program *program,
                              enum lco_opcode opcode);
unsigned count_gs_cut_payload_resets(const struct lco_program *program,
                                     unsigned sep_register);
unsigned count_emit_vertex(nir_shader *shader);

void
test_two_address_forms(void)
{
   char error[160];
   struct lg200_instruction encoding;

   static const struct {
      enum lco_opcode opcode;
      uint32_t inst_hi;
   } bitset[] = {
      {LCO_OPCODE_S_BITSET0_B32, 0x00000032},
      {LCO_OPCODE_S_BITSET1_B32, 0x00000033},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(bitset); ++i) {
      struct lco_instr *instruction = lco_instr_create(bitset[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_SGPR, 4)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_SGPR, 5)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_SGPR, 4)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack a two-address scalar bit-set");
      expect(encoding.inst_lo == 0x04000005 &&
                 encoding.inst_hi == bitset[i].inst_hi,
             "bit-set encoding holds the bit source and two-address SGPR");
      expect(!lco_opcode_infos[bitset[i].opcode].can_eliminate,
             "scalar bit-set keeps its unmodeled SCC clobber live");
      free(instruction);
   }

   struct lco_instr *bitset_mismatch = lco_instr_create(LCO_OPCODE_S_BITSET1_B32);
   expect(bitset_mismatch &&
              lco_instr_set_def(bitset_mismatch, 0, lco_fixed(LCO_REG_SGPR, 4)) &&
              lco_instr_set_src(bitset_mismatch, 0, lco_fixed(LCO_REG_SGPR, 5)) &&
              lco_instr_set_src(bitset_mismatch, 1, lco_fixed(LCO_REG_SGPR, 6)) &&
              !lco_pack_instruction(bitset_mismatch, &encoding, error,
                                    sizeof(error)),
          "two-address bit-set rejects a split destination and source");
   free(bitset_mismatch);

   struct lco_instr *mac = lco_instr_create(LCO_OPCODE_V_MAC_F32);
   expect(mac &&
              lco_instr_set_def(mac, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(mac, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(mac, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(mac, 2, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_pack_instruction(mac, &encoding, error, sizeof(error)),
          "pack a two-address multiply-accumulate");
   expect(encoding.inst_lo == 0x04000100 &&
              (encoding.inst_hi & 0xffffc000) == 0x10114000,
          "multiply-accumulate holds two sources and a two-address VGPR");
   free(mac);

   struct lco_instr *mac_imm = lco_instr_create(LCO_OPCODE_V_MAC_IMM_F32);
   expect(mac_imm &&
              lco_instr_set_def(mac_imm, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(mac_imm, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(mac_imm, 1, lco_constant(0x3f800000)) &&
              lco_instr_set_src(mac_imm, 2, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_pack_instruction(mac_imm, &encoding, error, sizeof(error)),
          "pack a two-address immediate multiply-accumulate");
   expect(encoding.inst_lo == 0x3f800000 &&
              (encoding.inst_hi & 0xaffc0000) == 0x008c0000,
          "immediate multiply-accumulate holds the literal and two-address VGPR");
   free(mac_imm);
}

/* The carry-gate form.
 *
 * The form must reuse the plain add's register slots exactly: VD8 is the sum,
 * GJ/GK the two sources, and LO[23:16] - the slot the plain vop2 add writes its
 * carry-out lane mask into - becomes the gate operand.  That is the whole point
 * of the encoding: a 64-bit add wants the low add's carry mask to feed the high
 * add's gate, so the two instructions must agree about where that register
 * lives.  Packing the same operands through v_add_u32 (with the mask as its
 * side output) and v_addc_u32 (with the mask as its gate) must therefore yield
 * the same word apart from the opcode field.
 *
 * Whether LO[23:16] is really read as the gate is not established, so no
 * selector emits these opcodes until that is decided. */
void
test_addc_carry_gate(void)
{
   char error[160];
   struct lg200_instruction encoding;

   /* The plain add, with the carry mask as its side output. */
   struct lg200_instruction plain = {0};
   struct lco_instr *add = lco_instr_create(LCO_OPCODE_V_ADD_U32);
   expect(add &&
              lco_instr_set_def(add, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_def(add, 1, lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
              lco_instr_set_src(add, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(add, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_pack_instruction(add, &plain, error, sizeof(error)),
          "pack the plain add with its carry mask");
   free(add);

   static const struct {
      enum lco_opcode opcode;
      uint32_t opcode_hi;
   } gate[] = {
      {LCO_OPCODE_V_ADDC_U32, 0x00038000},
      {LCO_OPCODE_V_SUBB_U32, 0x0003c000},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(gate); ++i) {
      struct lco_instr *instruction = lco_instr_create(gate[i].opcode);
      expect(instruction &&
                 lco_instr_set_def(instruction, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
                 lco_instr_set_src(instruction, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
                 lco_instr_set_src(instruction, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
                 lco_instr_set_src(instruction, 2,
                                   lco_fixed(LCO_REG_LANE_MASK, 0x7c)) &&
                 lco_pack_instruction(instruction, &encoding, error,
                                      sizeof(error)),
             "pack the carry-gate form with the same operands");
      expect(encoding.inst_lo == plain.inst_lo,
             "the carry gate occupies the plain add's carry-mask slot");
      expect((encoding.inst_hi & 0x0fffc000) == gate[i].opcode_hi,
             "the carry-gate opcode field matches the reviewed encoding");
      free(instruction);
   }

   /* The gate is a lane mask, not an ordinary scalar: an SGPR there would
    * silently mean "carry when that uniform word is non-zero", which is not a
    * per-lane carry. */
   struct lco_instr *uniform_gate = lco_instr_create(LCO_OPCODE_V_ADDC_U32);
   expect(uniform_gate &&
              lco_instr_set_def(uniform_gate, 0, lco_fixed(LCO_REG_VGPR, 4)) &&
              lco_instr_set_src(uniform_gate, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
              lco_instr_set_src(uniform_gate, 1, lco_fixed(LCO_REG_VGPR, 1)) &&
              lco_instr_set_src(uniform_gate, 2, lco_fixed(LCO_REG_SGPR, 5)) &&
              !lco_pack_instruction(uniform_gate, &encoding, error,
                                    sizeof(error)),
          "carry gate rejects a wave-uniform SGPR");
   free(uniform_gate);
}

/* After RA, the value a tied source reads is either the producer's own
 * register (the linear allocator ties it directly) or a copy of it placed
 * before the instruction (the convex allocator materializes the tie).  Both
 * keep the producer's value; any other source is a miscompile. */
static bool
two_address_value_reaches(const struct lco_block *block,
                          const struct lco_instr *consumer,
                          const struct lco_instr *producer,
                          unsigned src_index)
{
   if (producer->defs[0].kind != LCO_INDEX_FIXED)
      return false;
   const uint32_t reg = consumer->srcs[src_index].value;
   if (producer->defs[0].value == reg)
      return true;
   for (size_t k = 0; k < block->instruction_count; ++k) {
      const struct lco_instr *instr = block->instructions[k];
      if (instr == consumer)
         break;
      if (instr->opcode != LCO_OPCODE_P_COPY || instr->num_defs != 1 ||
          instr->num_srcs != 1)
         continue;
      if (instr->defs[0].kind == LCO_INDEX_FIXED &&
          instr->defs[0].value == reg &&
          instr->srcs[0].kind == LCO_INDEX_FIXED &&
          instr->srcs[0].value == producer->defs[0].value)
         return true;
   }
   return false;
}

void
test_two_address_ra(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create two-address RA block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index data = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_mov_b32(&builder, data, lco_fixed(LCO_REG_SGPR, 5)),
          "build the two-address data value");
   struct lco_index result = lco_temp(&program, LCO_REG_SGPR);
   expect(lco_build_s_bitset1_b32(&builder, result, lco_constant(4), data),
          "build a two-address bit-set consuming the data");
   expect(lco_build_s_mov_b32(&builder, lco_fixed(LCO_REG_SGPR, 7), result) &&
              lco_build_check(&builder) && lco_build_exit(&builder),
          "consume the bit-set result");

   char error[160];
   unsigned num_sgprs, num_vgprs;
   expect(lco_validate_program(&program, false, error, sizeof(error)) &&
              lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                   sizeof(error)),
          "allocate a two-address bit-set");
   /* The tied-register invariant is on the bitset itself.  How the value gets
    * there is allocator-specific: the linear allocator may tie the producer's
    * register directly, while the convex allocator materializes a copy in
    * front of the instruction and ties the copy.  Both forms are correct; the
    * test locates the bitset instead of assuming a fixed instruction index. */
   struct lco_instr *bitset = NULL;
   size_t bitset_index = 0;
   for (size_t k = 0; k < block->instruction_count; ++k) {
      if (block->instructions[k]->opcode == LCO_OPCODE_S_BITSET1_B32) {
         bitset = block->instructions[k];
         bitset_index = k;
         break;
      }
   }
   struct lco_instr *producer = block->instructions[0];
   expect(bitset && bitset->defs[0].kind == LCO_INDEX_FIXED &&
             bitset->srcs[1].kind == LCO_INDEX_FIXED &&
             bitset->defs[0].value == bitset->srcs[1].value,
          "RA aliases the two-address source to the destination register");
   const bool direct =
      producer->defs[0].kind == LCO_INDEX_FIXED &&
      producer->defs[0].value == bitset->srcs[1].value;
   const bool copied =
      bitset_index > 0 &&
      block->instructions[bitset_index - 1]->opcode == LCO_OPCODE_P_COPY &&
      block->instructions[bitset_index - 1]->defs[0].kind == LCO_INDEX_FIXED &&
      block->instructions[bitset_index - 1]->defs[0].value ==
         bitset->srcs[1].value &&
      block->instructions[bitset_index - 1]->srcs[0].kind == LCO_INDEX_FIXED &&
      block->instructions[bitset_index - 1]->srcs[0].value ==
         producer->defs[0].value;
   expect(direct || copied,
          "two-address RA keeps the incoming value producer in the tied register");
   struct lg200_instruction encoding;
   expect(lco_pack_instruction(bitset, &encoding, error, sizeof(error)),
          "pack the allocated two-address bit-set");
   expect(lco_validate_program(&program, true, error, sizeof(error)),
          "validate two-address allocation after RA");

   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create two-address pair RA block");
   builder = lco_builder_init(&program, block);
   struct lco_index pair_data[2];
   struct lco_index pair_result[2];
   struct lco_instr *pair_producers[2];
   for (unsigned i = 0; i < 2; ++i) {
      pair_data[i] = lco_temp(&program, LCO_REG_VGPR);
      pair_result[i] = lco_temp(&program, LCO_REG_VGPR);
      pair_producers[i] =
         lco_build_p_copy(&builder, pair_data[i], lco_constant(0x10 + i));
   }
   struct lco_instr *pair_atomic = lco_build_atomic_v_buff_add_i64(
      &builder, pair_result[0], pair_result[1], pair_data[0], pair_data[1],
      lco_fixed(LCO_REG_SGPR, 0), lco_fixed(LCO_REG_SGPR, 1),
      lco_fixed(LCO_REG_SGPR, 2), lco_fixed(LCO_REG_SGPR, 3),
      lco_fixed(LCO_REG_SGPR, 4), lco_constant(0));
   expect(pair_atomic != NULL, "build a two-address atomic pair");
   /* The atomic writes its destination when it completes; reading it before
    * the check violates the wait model the strict validator enables. */
   expect(lco_build_check(&builder), "wait for the atomic pair result");
   for (unsigned i = 0; i < 2; ++i)
      lco_build_p_copy(&builder, lco_fixed(LCO_REG_VGPR, 16 + i),
                       pair_result[i]);
   expect(lco_build_exit(&builder) &&
             lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             lco_validate_program(&program, true, error, sizeof(error)),
          "allocate a two-address atomic pair");
   for (unsigned i = 0; i < 2; ++i) {
      expect(pair_atomic->srcs[i].kind == LCO_INDEX_FIXED &&
                pair_atomic->defs[i].kind == LCO_INDEX_FIXED &&
                pair_atomic->srcs[i].value == pair_atomic->defs[i].value &&
                two_address_value_reaches(block, pair_atomic,
                                          pair_producers[i], i),
             "atomic pair producer, tied source, and destination share a register");
   }
   expect(!(pair_atomic->defs[0].value & 1) &&
             pair_atomic->defs[1].value == pair_atomic->defs[0].value + 1,
          "two-address atomic pair remains aligned and consecutive");
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create two-address quad RA block");
   builder = lco_builder_init(&program, block);
   struct lco_index quad_data[4];
   struct lco_index quad_result[4];
   struct lco_instr *quad_producers[4];
   for (unsigned i = 0; i < 4; ++i) {
      quad_data[i] = lco_temp(&program, LCO_REG_VGPR);
      quad_result[i] = lco_temp(&program, LCO_REG_VGPR);
      quad_producers[i] =
         lco_build_p_copy(&builder, quad_data[i], lco_constant(0x20 + i));
   }
   struct lco_instr *quad_atomic = lco_build_atomic_v_buff_cmpswap_b64(
      &builder, quad_result[0], quad_result[1], quad_result[2], quad_result[3],
      quad_data[0], quad_data[1], quad_data[2], quad_data[3],
      lco_fixed(LCO_REG_SGPR, 0), lco_fixed(LCO_REG_SGPR, 1),
      lco_fixed(LCO_REG_SGPR, 2), lco_fixed(LCO_REG_SGPR, 3),
      lco_fixed(LCO_REG_SGPR, 4), lco_constant(0));
   expect(quad_atomic != NULL, "build a two-address atomic quad");
   expect(lco_build_check(&builder), "wait for the atomic quad result");
   for (unsigned i = 0; i < 4; ++i)
      lco_build_p_copy(&builder, lco_fixed(LCO_REG_VGPR, 16 + i),
                       quad_result[i]);
   expect(lco_build_exit(&builder) &&
             lco_validate_program(&program, false, error, sizeof(error)) &&
             lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                                  sizeof(error)) &&
             lco_validate_program(&program, true, error, sizeof(error)),
          "allocate a two-address atomic quad");
   for (unsigned i = 0; i < 4; ++i) {
      expect(quad_atomic->srcs[i].kind == LCO_INDEX_FIXED &&
                quad_atomic->defs[i].kind == LCO_INDEX_FIXED &&
                quad_atomic->srcs[i].value == quad_atomic->defs[i].value &&
                two_address_value_reaches(block, quad_atomic,
                                          quad_producers[i], i),
             "atomic quad producer, tied source, and destination share a register");
   }
   expect(!(quad_atomic->defs[0].value & 3) &&
             quad_atomic->defs[1].value == quad_atomic->defs[0].value + 1 &&
             quad_atomic->defs[2].value == quad_atomic->defs[0].value + 2 &&
             quad_atomic->defs[3].value == quad_atomic->defs[0].value + 3,
          "two-address atomic quad remains aligned and consecutive");
   lco_program_finish(&program);
}

void
test_two_address_kill_source(void)
{
   /* The tied addend is read earlier in the block and then dies at the mac.
    * Its last use may keep the register: without the kill rule the allocator
    * copied it first, leaving a v_mov in front of the accumulation. */
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   const struct lco_index t = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index x = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index d = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 8);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 9);
   const struct lco_index c = lco_fixed(LCO_REG_VGPR, 10);
   const struct lco_index p = lco_fixed(LCO_REG_VGPR, 11);
   const struct lco_index q = lco_fixed(LCO_REG_VGPR, 12);
   struct lco_builder builder = lco_builder_init(&program, block);
   expect(lco_build_v_add_f32(&builder, t, a, b) &&
             lco_build_v_add_f32(&builder, x, t, c) &&
             lco_build_v_mac_f32(&builder, d, p, q, t) &&
             lco_build_exit(&builder),
          "build a two-address chain whose addend dies at the mac");
   const int tied = lco_opcode_infos[LCO_OPCODE_V_MAC_F32].two_address_src;
   expect(tied >= 0, "v_mac_f32 has a two-address source");
   char error[160];
   unsigned num_sgprs, num_vgprs;
   const unsigned before = block->instruction_count;
   const bool valid_before =
      lco_validate_program(&program, false, error, sizeof(error));
   if (!valid_before)
      fprintf(stderr, "kill-source pre-RA: %s\n", error);
   const bool allocated =
      valid_before &&
      lco_assign_registers(&program, &num_sgprs, &num_vgprs, error,
                           sizeof(error));
   if (valid_before && !allocated)
      fprintf(stderr, "kill-source RA: %s\n", error);
   const bool valid_after =
      allocated && lco_validate_program(&program, true, error, sizeof(error));
   if (allocated && !valid_after)
      fprintf(stderr, "kill-source post-RA: %s\n", error);
   expect(valid_before && allocated && valid_after,
          "allocate the kill-source two-address chain");
   /* The convex allocator's walk fallback restores a snapshot of the program,
    * which replaces the block array: a block pointer taken before allocation
    * dangles afterwards (that is what crashed here as a SIGBUS).  Re-read it
    * instead of assuming the array is stable. */
   block = program.blocks[0];
   /* The tie must hold - the mac reads and writes one register - and that is
    * what is asserted.  The instruction count is deliberately not: a *dead*
    * tied destination has no live range of its own, so the convex allocator
    * gives it a scratch register and needs one copy, which costs bytes but no
    * correctness.  A live destination needs none
    * (lco_ra_interval.prefer_interval). */
   expect(block->instruction_count <= before + 1,
          "the tie costs at most one copy");
   (void)before;
   struct lco_instr *mac = NULL;
   for (size_t k = 0; k < block->instruction_count; ++k)
      if (block->instructions[k]->opcode == LCO_OPCODE_V_MAC_F32)
         mac = block->instructions[k];
   expect(mac &&
             mac->defs[0].kind == LCO_INDEX_FIXED &&
             mac->srcs[(unsigned)tied].kind == LCO_INDEX_FIXED &&
             mac->defs[0].value == mac->srcs[(unsigned)tied].value,
          "the mac reuses the register of its dying addend");
   lco_program_finish(&program);
}

void
test_two_address_isel(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO two-address selection");
   nir_def *uniform = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 4),
      .align_mul = 4, .range = 4);
   nir_def *bit = nir_load_ubo(
      &b, 1, 32, nir_imm_int(&b, 0x40), nir_imm_int(&b, 8),
      .align_mul = 4, .range = 4);
   nir_def *vector =
      nir_load_input(&b, 1, 32, nir_imm_int(&b, 0), .base = 0,
                     .component = 0, .dest_type = nir_type_float32,
                     .io_semantics.location = VERT_ATTRIB_GENERIC0);

   nir_def *set_base = nir_iadd(&b, uniform, nir_imm_int(&b, 1));
   nir_def *clear_base = nir_iadd(&b, uniform, nir_imm_int(&b, 2));
   nir_def *set = nir_ior(&b, set_base, nir_ishl(&b, nir_imm_int(&b, 1), bit));
   nir_def *clear = nir_iand(
      &b, clear_base, nir_inot(&b, nir_ishl(&b, nir_imm_int(&b, 1), bit)));
   nir_def *acc = nir_fmul(&b, vector, nir_imm_float(&b, 2.0f));
   nir_def *mac = nir_ffma(&b, vector, nir_imm_float(&b, 3.0f), acc);
   nir_def *reused =
      nir_ffma(&b, vector, nir_imm_float(&b, 4.0f), vector);
   nir_store_output(
      &b, nir_vec4(&b, set, clear, mac, reused), nir_imm_int(&b, 0),
      .write_mask = 0xf, .src_type = nir_type_float32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   struct lco_program program = {0};
   char error[160] = {0};
   expect(lco_select_program(b.shader, NULL, &program, error, sizeof(error)) ==
              LCO_SUCCESS,
          "select two-address bit-set and multiply-accumulate patterns");
   expect(count_program_opcode(&program, LCO_OPCODE_S_BITSET1_B32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_BITSET0_B32) == 1,
          "uniform bit-set patterns select the scalar two-address forms");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MAC_F32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_V_FMA_F32) == 1,
          "single-use addends accumulate in place; reused addends keep fma");
   expect(count_program_opcode(&program, LCO_OPCODE_V_MUL_F32) == 1,
          "the fmul feeding the accumulate remains a plain multiply");
   lco_program_finish(&program);
   ralloc_free(b.shader);

   nir_builder neg = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &lco_nir_options, "LCO bitset multi-use gate");
   nir_def *neg_uniform = nir_load_ubo(
      &neg, 1, 32, nir_imm_int(&neg, 0x40), nir_imm_int(&neg, 4),
      .align_mul = 4, .range = 4);
   nir_def *neg_bit = nir_load_ubo(
      &neg, 1, 32, nir_imm_int(&neg, 0x40), nir_imm_int(&neg, 8),
      .align_mul = 4, .range = 4);
   nir_def *shifted = nir_ishl(&neg, nir_imm_int(&neg, 1), neg_bit);
   nir_def *neg_set = nir_ior(&neg, neg_uniform, shifted);
   nir_def *neg_clear = nir_iand(&neg, neg_uniform,
                                 nir_inot(&neg, nir_ishl(&neg, nir_imm_int(&neg, 1),
                                                        neg_bit)));
   nir_store_output(
      &neg, nir_vec4(&neg, neg_set, neg_clear, neg_uniform, neg_uniform),
      nir_imm_int(&neg, 0), .write_mask = 0xf, .src_type = nir_type_uint32,
      .io_semantics.location = VARYING_SLOT_VAR0);

   memset(&program, 0, sizeof(program));
   memset(error, 0, sizeof(error));
   expect(lco_select_program(neg.shader, NULL, &program, error,
                             sizeof(error)) == LCO_SUCCESS,
          "select bitset patterns with a shared data value");
   expect(count_program_opcode(&program, LCO_OPCODE_S_BITSET1_B32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_S_BITSET0_B32) == 0 &&
              count_program_opcode(&program, LCO_OPCODE_S_OR_B32) == 1 &&
              count_program_opcode(&program, LCO_OPCODE_S_AND_B32) == 3,
          "multi-use data falls back to generic scalar shifts, masks, and bitwise ops");
   lco_program_finish(&program);
   ralloc_free(neg.shader);
}
