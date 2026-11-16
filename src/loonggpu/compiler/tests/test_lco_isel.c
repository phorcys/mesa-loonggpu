/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_eval.h"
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
test_pack_operand_refusals(void)
{
   struct lg200_instruction encoding;
   char error[160];

   struct lco_instr *unaligned_export =
      lco_instr_create(LCO_OPCODE_SIOWRROT_IMM_C4);
   expect(unaligned_export &&
             lco_instr_set_src(unaligned_export, 0,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(unaligned_export, 1,
                               lco_fixed(LCO_REG_VGPR, 2)) &&
             lco_instr_set_src(unaligned_export, 2,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(unaligned_export, 3,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(unaligned_export, 4, lco_constant(0)) &&
             lco_instr_set_src(unaligned_export, 5, lco_constant(4)) &&
             lco_instr_set_src(unaligned_export, 6, lco_constant(0)) &&
             lco_instr_set_src(unaligned_export, 7, lco_constant(0)) &&
             !lco_pack_instruction(unaligned_export, &encoding, error,
                                   sizeof(error)),
          "packer rejects an unaligned four-VGPR export tuple");
   free(unaligned_export);

   struct lco_instr *flat_interp =
      lco_instr_create(LCO_OPCODE_V_INTERP_MOV_B32);
   expect(flat_interp &&
             lco_instr_set_src(flat_interp, 0,
                               lco_fixed(LCO_REG_VGPR, 16)) &&
             lco_instr_set_src(flat_interp, 1,
                               lco_fixed(LCO_REG_SGPR, 2)) &&
             lco_instr_set_src(flat_interp, 2,
                               lco_fixed(LCO_REG_VGPR, 16)) &&
             lco_pack_instruction(flat_interp, &encoding, error,
                                  sizeof(error)),
          "pack reviewed in-place flat interpolation");
   expect(lco_instr_set_src(flat_interp, 2,
                            lco_fixed(LCO_REG_VGPR, 17)) &&
             !lco_pack_instruction(flat_interp, &encoding, error,
                                   sizeof(error)),
          "flat interpolation rejects an unreviewed split destination");
   free(flat_interp);

   struct lco_instr *first =
      lco_instr_create(LCO_OPCODE_V_FIRSTV2S_B32);
   expect(first &&
             lco_instr_set_def(first, 0,
                               lco_fixed(LCO_REG_SGPR, 25)) &&
             lco_instr_set_src(first, 0,
                               lco_fixed(LCO_REG_VGPR, 10)) &&
             lco_pack_instruction(first, &encoding, error, sizeof(error)),
          "pack a first-active vector-to-scalar read");
   expect(lco_instr_set_src(first, 0,
                            lco_fixed(LCO_REG_SGPR, 10)) &&
             !lco_pack_instruction(first, &encoding, error, sizeof(error)),
          "first-active tuple rejects an SGPR source");
   free(first);

   struct lco_instr *shift = lco_instr_create(LCO_OPCODE_V_SLL_B32);
   expect(shift &&
             lco_instr_set_def(shift, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(shift, 0, lco_fixed(LCO_REG_VGPR, 0)) &&
             lco_instr_set_src(shift, 1, lco_constant(4)) &&
             lco_pack_instruction(shift, &encoding, error, sizeof(error)),
          "pack vector shift with an inline integer selector");
   expect(lco_instr_set_src(shift, 1, lco_constant(65)) &&
             !lco_pack_instruction(shift, &encoding, error, sizeof(error)),
          "reject integer selectors outside the reviewed inline range");
   free(shift);

   struct lco_instr *unaligned_store =
      lco_instr_create(LCO_OPCODE_STORE_V_BUFF_B64);
   expect(unaligned_store &&
             lco_instr_set_src(unaligned_store, 0,
                               lco_fixed(LCO_REG_VGPR, 3)) &&
             lco_instr_set_src(unaligned_store, 1,
                               lco_fixed(LCO_REG_VGPR, 4)) &&
             lco_instr_set_src(unaligned_store, 2,
                               lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(unaligned_store, 3,
                               lco_fixed(LCO_REG_SGPR, 0)) &&
             lco_instr_set_src(unaligned_store, 4, lco_constant(0)) &&
             !lco_pack_instruction(unaligned_store, &encoding, error,
                                   sizeof(error)),
          "packer rejects an unaligned two-dword store tuple");
   free(unaligned_store);

   const enum lco_opcode permutes[] = {LCO_OPCODE_V_BPERM_SM_B32, LCO_OPCODE_V_PERM_SM_B32};
   for (unsigned i = 0; i < ARRAY_SIZE(permutes); ++i) {
      struct lco_instr *permute = lco_instr_create(permutes[i]);
      expect(permute &&
                lco_instr_set_def(permute, 0,
                                  lco_fixed(LCO_REG_VGPR, 11)) &&
                lco_instr_set_src(permute, 0,
                                  lco_fixed(LCO_REG_VGPR, 9)) &&
                lco_instr_set_src(permute, 1,
                                  lco_fixed(LCO_REG_VGPR, 10)) &&
                lco_pack_instruction(permute, &encoding, error,
                                     sizeof(error)),
             "pack a shared-memory permutation with vector addresses");
      expect(lco_instr_set_src(permute, 1,
                               lco_fixed(LCO_REG_SGPR, 10)) &&
                !lco_pack_instruction(permute, &encoding, error,
                                      sizeof(error)),
             "shared-memory permutation rejects a scalar byte address");
      free(permute);
   }
}

void
test_validation(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_instr *instr = lco_instr_create(LCO_OPCODE_EXIT);
   expect(block && instr && lco_instr_set_src(instr, 0, lco_constant(1)) &&
             lco_block_add_instr(block, instr),
          "build invalid program");

   char error[160];
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "operand count validation");
   lco_program_finish(&program);

   /* A check domain is four bits.  A stray high bit must fail closed here
    * rather than being silently masked away by the packer. */
   struct lco_program bad_domain;
   lco_program_init(&bad_domain, MESA_SHADER_VERTEX);
   struct lco_block *check_block = lco_program_create_block(&bad_domain);
   struct lco_instr *check = lco_instr_create(LCO_OPCODE_CHECK);
   struct lco_instr *end = lco_instr_create(LCO_OPCODE_EXIT);
   expect(check_block && check && end && (check->check_domain = 0x10, true) &&
             lco_block_add_instr(check_block, check) &&
             lco_block_add_instr(check_block, end),
          "build a check with a stray domain bit");
   expect(!lco_validate_program(&bad_domain, false, error, sizeof(error)),
          "a check domain outside four bits is rejected");
   lco_program_finish(&bad_domain);
}

void
test_cross_class_copy_diagnostic(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   struct lco_builder builder = lco_builder_init(&program, block);
   char error[160];

   expect(block != NULL &&
             lco_build_p_copy(&builder,
                              lco_fixed(LCO_REG_SGPR, 0),
                              lco_fixed(LCO_REG_VGPR, 0)),
          "build a cross-class VGPR-to-SGPR copy");
   expect(!lco_lower_program(&program, error, sizeof(error)),
          "reject a physical VGPR-to-SGPR copy without a uniformity proof");
   block->instructions[0]->srcs[0].uniformity = LCO_UNIFORM_YES;
   expect(!lco_lower_program(&program, error, sizeof(error)),
          "a stale annotation cannot turn an unconstrained input into a uniform word");

   lco_program_finish(&program);
}

/* 8-bit integer division and 8-bit float->int conversion.  nir_lower_idiv's
 * narrow path divides through f32 and converts the quotient back, which
 * materialises an f2i8; LCO's unary selector only takes 32-bit results, so
 * the shader used to be refused at selection with "NIR ALU f2i8 is not
 * implemented" (measured on the KHR cooperative-matrix int8 div case, whose
 * binary op reaches the compiler as an 8-bit division).  Both opcodes must
 * compile. */

/* The SIO rotate selector is a 12-bit field (M.chan12) but its pre-check used
 * UINT16_MAX, so a 13..16-bit selector passed and was then truncated into the
 * layout.  The bound is 0xfff and the diagnostic names the field. */
void
test_sio_rotate_selector_width(void)
{
   struct lg200_instruction encoding;
   char error[192] = {0};

   struct lco_instr *wide = lco_instr_create(LCO_OPCODE_SIOWRROT_IMM);
   expect(wide != NULL &&
             lco_instr_set_src(wide, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(wide, 1, lco_constant(0)) &&
             lco_instr_set_src(wide, 2, lco_constant(0)) &&
             lco_instr_set_src(wide, 3, lco_constant(0)) &&
             lco_instr_set_src(wide, 4, lco_constant(0x1000)),
          "build an SIO rotate with a 13-bit selector");
   expect(!lco_pack_instruction(wide, &encoding, error, sizeof(error)),
          "a selector above 0xfff is refused");
   free(wide);

   struct lco_instr *edge = lco_instr_create(LCO_OPCODE_SIOWRROT_IMM);
   expect(edge != NULL &&
             lco_instr_set_src(edge, 0, lco_fixed(LCO_REG_VGPR, 1)) &&
             lco_instr_set_src(edge, 1, lco_constant(0)) &&
             lco_instr_set_src(edge, 2, lco_constant(0)) &&
             lco_instr_set_src(edge, 3, lco_constant(0)) &&
             lco_instr_set_src(edge, 4, lco_constant(0xfff)) &&
             lco_pack_instruction(edge, &encoding, error, sizeof(error)),
          "a selector at the 0xfff boundary still packs");
   free(edge);
}

/* A de-SSA temporary is one register, so every definition of it has to agree
 * on the register class.  The phi/parallel-copy lowering is the one place a
 * second definition is legal, and the validator used to accept a class change
 * there - the allocator then placed the two definitions in different files
 * while every use kept the first class. */
void
test_register_class_redefinition_rejected(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create register class test block");
   struct lco_builder builder = lco_builder_init(&program, block);

   const struct lco_index vgpr = lco_temp(&program, LCO_REG_VGPR);
   const struct lco_index sgpr = { .kind = LCO_INDEX_TEMP,
                                   .reg_class = LCO_REG_SGPR,
                                   .value = vgpr.value };
   append_copy(&builder, vgpr, lco_constant(1));
   append_copy(&builder, sgpr, lco_constant(2));
   append_copy(&builder, lco_fixed(LCO_REG_VGPR, 7), vgpr);
   expect(lco_build_nop(&builder) && lco_build_exit(&builder),
          "append the class redefinition sequence");

   char error[160] = {0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "redefining a temporary in another register class is rejected");
   lco_program_finish(&program);
}

void
test_completed_merge_load(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   struct lco_builder head = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_builder arm = lco_builder_init(&program, lco_program_create_block(&program));
   struct lco_index word = lco_temp(&program, LCO_REG_VGPR);
   struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   struct lco_index desc = lco_fixed(LCO_REG_SGPR, 4);
   expect(lco_build_load_v_buff_b32(&head, word, addr, desc, lco_constant(0)),
          "emit a one-word parent load");
   struct lco_instr *wait = lco_build_check(&head);
   struct lco_instr *write = lco_build_v_mul_imm_i32(&arm, word, word, lco_constant(3));
   expect(wait && write && lco_build_exit(&arm), "emit the gated update");
   write->gate = lco_predicate(1);
   char error[200] = {0};
   wait->check_domain = 2;
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   wait->check_domain = 4;
   expect(lco_validate_program(&program, false, error, sizeof(error)),
          "logical merge legality is independent of the pending wait domain");
   expect(!lco_verify_hazard_waits(&program, error, sizeof(error)),
          "the parent load still needs a vector wait before the gated update");
   wait->check_domain = 2;
   write->gate = (struct lco_index){0};
   expect(!lco_validate_program(&program, false, error, sizeof(error)) &&
          strstr(error, "wait-class instruction"), "an unguarded write is outside the merge rule");
   lco_program_finish(&program);
}

void
test_grouped_ra_and_parallelcopy_lowering(void)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_VERTEX);
   struct lco_block *block = lco_program_create_block(&program);
   expect(block != NULL, "create grouped RA block");
   struct lco_builder builder = lco_builder_init(&program, block);

   struct lco_index tuple[4];
   for (unsigned i = 0; i < 4; ++i)
      tuple[i] = lco_temp(&program, LCO_REG_VGPR);
   expect(lco_build_p_parallelcopy4(
             &builder, tuple[0], tuple[1], tuple[2], tuple[3],
             lco_fixed(LCO_REG_VGPR, 0), lco_fixed(LCO_REG_SGPR, 3),
             lco_fixed(LCO_REG_VGPR, 4), lco_fixed(LCO_REG_VGPR, 6)),
          "build grouped parallel copy");
   expect(lco_build_siowrrot_imm_c4(&builder, tuple[0], tuple[1], tuple[2], tuple[3],
                                    lco_constant(0), lco_constant(4), lco_constant(0),
                                    lco_constant(0)) &&
             lco_build_sioexport(&builder, lco_constant(0), lco_constant(4)) &&
             lco_build_exit(&builder), "commit the four copied words to SIO");
   struct lco_binary binary = {0};
   expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.mask[0] = 1;
   state.vgpr[0][0] = 0x01234567;
   state.sgpr[3] = 0x89abcdef;
   state.vgpr[4][0] = 0xfedcba98;
   state.vgpr[6][0] = 0x76543210;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   expect(state.sio[0].committed == 4 && state.sio[0].channel[0] == 0x01234567 &&
             state.sio[0].channel[1] == 0x89abcdef && state.sio[0].channel[2] == 0xfedcba98 &&
             state.sio[0].channel[3] == 0x76543210,
          "the SIO receives the vector and scalar words in tuple order");
   lco_binary_finish(&binary);
   lco_program_finish(&program);

   lco_program_init(&program, MESA_SHADER_FRAGMENT);
   block = lco_program_create_block(&program);
   expect(block != NULL, "create scalar grouped RA block");
   builder = lco_builder_init(&program, block);
   struct lco_index offset[4];
   for (unsigned i = 0; i < 4; ++i)
      offset[i] = lco_temp(&program, LCO_REG_SGPR);
   const uint32_t descriptor[] = {0x2000, 1, 256, 0};
   expect(lco_build_p_parallelcopy_s4(
             &builder, offset[0], offset[1], offset[2], offset[3],
             lco_constant(descriptor[0]), lco_constant(descriptor[1]),
             lco_constant(descriptor[2]), lco_constant(descriptor[3])) &&
             lco_build_load_v_buff_u8(&builder, lco_fixed(LCO_REG_VGPR, 4),
                                      offset[0], lco_constant(1)) &&
             lco_build_check(&builder) && lco_build_exit(&builder),
          "use a four-word descriptor for a byte load");
   char error[160] = {0};
   unsigned sgprs, vgprs;
   expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)) &&
             lco_lower_program(&program, error, sizeof(error)), error);
   block = program.blocks[0];
   size_t load_at = 0;
   while (load_at < block->instruction_count &&
          block->instructions[load_at]->opcode != LCO_OPCODE_LOAD_V_BUFF_U8)
      ++load_at;
   expect(load_at < block->instruction_count, "find the byte load");
   struct lg200_instruction encoding;
   expect(lco_pack_instruction(block->instructions[load_at], &encoding, error,
                               sizeof(error)), error);
   /* LG200 memory rows encode the descriptor base in RJ8x4, LO[15:8]. */
   const unsigned base = (encoding.inst_lo >> 8) & 0xff;
   expect(!(base & 3) && base + 4 <= sgprs, "the encoded descriptor fits the launch");
   struct lco_block prefix = *block;
   prefix.instruction_count = load_at;
   struct lco_block *blocks[] = {&prefix};
   const struct lco_program setup = {.blocks = blocks, .block_count = 1};
   lco_eval_init(&state, 0);
   for (unsigned word = 0; word < 4; ++word)
      state.sgpr[base + word] = ~descriptor[word];
   expect(lco_eval_run(&setup, &state), lco_eval_unsupported_name(&state));
   for (unsigned word = 0; word < 4; ++word)
      expect(state.sgpr[base + word] == descriptor[word],
             "the encoded base addresses all four descriptor words at the load");

   lco_program_finish(&program);
}
