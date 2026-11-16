/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Exercise explicit instruction gates, lane preservation and hand-written
 * physical predicate reads and writes across CFG edges. */

#include "lco_alloc.h"
#include "lco_builder.h"
#include "lco_eval.h"
#include "lco_mask.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_pack.h"
#include "lco_nir_internal.h"
#include "lco_post_ra.h"
#include "lco_ra_verify.h"
#include "lco_ra_internal.h"

#include "compiler/nir/nir_builder.h"
#include "util/ralloc.h"

#include "lco_test_util.h"
#include "lco_effects.h"

#include <stdlib.h>
#include <string.h>

static struct lco_index
mask_temp(struct lco_program *program)
{
   return lco_temp(program, LCO_REG_LANE_MASK);
}

static struct lco_index
vector_temp(struct lco_program *program)
{
   return lco_temp(program, LCO_REG_VGPR);
}

static struct lco_index
predicate(unsigned slot)
{
   return lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + slot);
}

static struct lco_builder
block_builder(struct lco_program *program, size_t block)
{
   return lco_builder_init(program, program->blocks[block]);
}

/* The first vector instruction of the block, which is the one the test asks
 * about (the fixtures keep exactly one). */
static const struct lco_instr *
first_vector(const struct lco_program *program, size_t block)
{
   const struct lco_block *lco_block = program->blocks[block];
   for (size_t i = 0; i < lco_block->instruction_count; ++i)
      if (lco_block->instructions[i]->opcode == LCO_OPCODE_V_MOV_B32)
         return lco_block->instructions[i];
   return NULL;
}

/* if (cond) store 1; else store 2; then the merge.
 *
 * Branch block: the parent copy, the two region values, the install of the
 * then value and the "skip the then arm when it is empty" branch.  The else
 * arm installs its own value, the merge installs the parent back. */
static void
build_diamond(struct lco_program *program, struct lco_index *then_value,
              struct lco_index *else_value)
{
   const struct lco_index parent = mask_temp(program);
   const struct lco_index cond = mask_temp(program);
   const struct lco_index then_mask = mask_temp(program);
   const struct lco_index else_mask = mask_temp(program);
   const struct lco_index v0 = vector_temp(program);
   const struct lco_index v1 = vector_temp(program);

   struct lco_builder b = block_builder(program, 0);
   /* The vector moves read v1, so the fixture has to define it. */
   expect(lco_build_v_mov_imm_b32(&b, v1, lco_constant(0)) != NULL &&
             lco_build_s_and_b32(&b, parent, predicate(0), predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, cond, parent, predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, then_mask, parent, cond) != NULL &&
             lco_build_s_andn2_b32(&b, else_mask, parent, cond) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), then_mask) != NULL &&
             lco_build_czb(&b, then_mask, lco_constant(2)) != NULL,
          "emit the branch block");

   b = block_builder(program, 1);
   expect(lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_czb(&b, else_mask, lco_constant(3)) != NULL,
          "emit the then arm");

   b = block_builder(program, 2);
   expect(lco_build_s_mov_b32(&b, predicate(0), else_mask) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL,
          "emit the else arm");

   b = block_builder(program, 3);
   expect(lco_build_s_mov_b32(&b, predicate(0), parent) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the merge");

   *then_value = then_mask;
   *else_value = else_mask;
}

static struct lco_program
new_program(unsigned blocks)
{
   struct lco_program program;
   lco_program_init(&program, MESA_SHADER_COMPUTE);
   for (unsigned b = 0; b < blocks; ++b)
      expect(lco_program_create_block(&program) != NULL, "create every block");
   program.entry_exec = predicate(0);
   return program;
}


/* pj2 must name the register the emission gave the value.  It is the only
 * thing that decides which lanes an instruction runs for, so a pass that
 * rewrote one without the other would produce a well-formed instruction that
 * runs for the wrong lanes - and no other check can see it. */
void
test_mask_emit_pj2_must_match_the_allocation(void)
{
   struct lco_program program = new_program(4);
   struct lco_index then_value, else_value;
   build_diamond(&program, &then_value, &else_value);

   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   unsigned sgprs, vgprs;
   expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);

   struct lco_instr *victim = (struct lco_instr *)first_vector(&program, 1);
   expect(victim != NULL, "the arm has an instruction to break");
   struct lco_index original = victim->gate;
   expect(original.kind == LCO_INDEX_FIXED && lco_gate_selector(victim) < LCO_PREDICATE_COUNT,
          "mask allocation must resolve the gate operand");
   victim->gate = lco_fixed(LCO_REG_SGPR, 12);
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a scalar home cannot gate the instruction");
   victim->gate = original;
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   lco_program_finish(&program);
}

void
test_mask_emit_explicit_exec_read(void)
{
   struct lco_program program = new_program(1);
   struct lco_builder b = block_builder(&program, 0);
   const struct lco_index region = mask_temp(&program);
   const struct lco_index input = lco_fixed(LCO_REG_SGPR, 7);
   const struct lco_index result = lco_fixed(LCO_REG_SGPR, 8);
   expect(lco_build_s_and_b32(&b, region, predicate(0), input) &&
          lco_build_s_mov_b32(&b, predicate(0), region) &&
          lco_build_s_mov_b32(&b, result, predicate(0)) &&
          lco_build_exit(&b), "capture the installed execution mask");

   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   unsigned sgprs, vgprs;
   expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.mask[0] = 0xf;
   state.sgpr[7] = 0x5;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   expect(state.sgpr[8] == 0x5, "scalar capture sees the active region");
   lco_program_finish(&program);
}

void
test_mask_emit_preserves_sio_mask_at_join(void)
{
   struct lco_program program = new_program(4);
   program.stage = MESA_SHADER_FRAGMENT;
   struct lco_index then_value, else_value;
   build_diamond(&program, &then_value, &else_value);

   struct lco_block *join = program.blocks[3];
   const struct lco_index value = join->instructions[1]->srcs[0];
   for (unsigned i = 2; i > 0; --i) {
      lco_free(join->instructions[i]);
      lco_block_remove_instr_at(join, i);
   }
   struct lco_builder b = block_builder(&program, 3);
   expect(lco_build_siowrrot_imm(&b, value, lco_constant(1), lco_constant(1),
                               lco_constant(0), lco_constant(0)) &&
          lco_build_sioexport(&b, lco_constant(1), lco_constant(1)) &&
          lco_build_exit(&b),
          "export a color using the reconverged fragment mask");

   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   unsigned sgprs, vgprs;
   expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.mask[0] = 1u;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   expect(state.sio[1].committed == 1, "the live fragment exports its color");
   lco_program_finish(&program);
}

/* Both arms install p1. At the join p1 takes the value from the executed
 * edge, while PJ2=0 still denotes the launch mask. */
void
test_mask_emit_edge_arguments(void)
{
   struct lco_program program = new_program(4);
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, 9), lco_constant(2)), "branch");
   for (unsigned arm = 1; arm <= 2; ++arm) {
      b = block_builder(&program, arm);
      expect(lco_build_s_mov_b32(&b, predicate(1), lco_fixed(LCO_REG_SGPR, 5 + arm)),
             "define p1 on the incoming edge");
      if (arm == 1)
         expect(lco_build_b(&b, lco_constant(3)), "skip second arm");
   }
   b = block_builder(&program, 3);
   struct lco_instr *even = lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, 2),
                                                    lco_constant(7));
   expect(even != NULL, "build gated write");
   even->gate = lco_predicate(1);
   expect(lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, 3), lco_constant(9)) &&
          lco_build_exit(&b), "write in all launched lanes");
   char error[192] = {0};
   struct lco_instr *def = program.blocks[2]->instructions[0];
   def->defs[0] = predicate(2);
   expect(!lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)) &&
          strstr(error, "uninitialized mask p1"), "reject one undefined phi argument");
   def->defs[0] = predicate(1);
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   for (unsigned arm = 0; arm < 2; ++arm) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[6] = 0x55;
      state.sgpr[7] = 0xaa;
      state.sgpr[9] = arm;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < state.lanes; ++i) {
         expect(state.vgpr[2][i] == (((i & 1) == arm) ? 7 : 0), "p1 from selected edge");
         expect(state.vgpr[3][i] == 9, "p1 write preserves the p0 execution domain");
      }
   }
   lco_program_finish(&program);
}

/* One instruction writes one mask register.  Two would name two governing
 * values for what follows, and nothing the selector emits looks like that. */
void
test_mask_emit_rejects_two_mask_writes(void)
{
   struct lco_program program = new_program(1);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_v_mov_imm_b32(&b, v1, lco_constant(0)) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the block");

   /* The builder refuses a mask parallel copy (its destinations are vector
    * registers), so the shape is written by hand: one instruction, two mask
    * registers. */
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_PARALLELCOPY2);
   expect(copy != NULL, "create the copy");
   copy->num_defs = 2;
   copy->num_srcs = 2;
   copy->defs[0] = predicate(1);
   copy->defs[1] = predicate(2);
   copy->srcs[0] = predicate(0);
   copy->srcs[1] = predicate(0);
   expect(lco_block_insert_instr_at(program.blocks[0], 0, copy),
          "put the copy in front");

   char error[192] = {0};
   expect(!lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)),
          "a copy that writes two mask registers is not an install");
   lco_program_finish(&program);
}

/* Rotate three words, or exchange the outer pair with the middle word
 * untouched. Only lanes selected on this edge contribute. */
static struct lco_program
build_masked_permutation(bool rotate, bool sequential, bool prefix)
{
   const unsigned copy_block = prefix ? 1 : 0;
   struct lco_program program = new_program(copy_block + 2);
   const struct lco_index launch = lco_temp(&program, LCO_REG_SGPR);
   program.entry_exec = launch;
   const struct lco_index edge = mask_temp(&program);
   const struct lco_index a = vector_temp(&program);
   const struct lco_index b = vector_temp(&program);
   const struct lco_index c = vector_temp(&program);
   struct lco_builder build = block_builder(&program, 0);
   struct lco_instr *capture = lco_build_s_mov_b32(&build, launch, predicate(0));
   expect(capture != NULL, "capture the launch mask");
   capture->is_entry_capture = true;
   build = block_builder(&program, copy_block);
   const struct lco_index alias = mask_temp(&program);
   expect(lco_build_s_mov_b32(&build, alias, launch) &&
          lco_build_v_add_imm_u32(&build, a, lco_fixed(LCO_REG_VGPR, 0), lco_constant(100)) &&
          lco_build_v_add_imm_u32(&build, b, lco_fixed(LCO_REG_VGPR, 0), lco_constant(200)) &&
          lco_build_v_add_imm_u32(&build, c, lco_fixed(LCO_REG_VGPR, 0), lco_constant(300)) &&
          lco_build_s_and_b32(&build, edge, alias, lco_fixed(LCO_REG_SGPR, 7)) &&
          lco_build_s_mov_b32(&build, predicate(0), edge), "install the edge mask");
   const struct lco_index first = rotate ? b : c;
   const struct lco_index second = rotate ? c : b;
   if (sequential) {
      /* Deliberately overwrite a before the last move can read it. */
      expect(lco_build_p_copy(&build, a, first) &&
             lco_build_p_copy(&build, b, second) &&
             lco_build_p_copy(&build, c, a), "build ordered edge writes");
   } else {
      expect(lco_build_p_parallelcopy3(&build, a, b, c, first, second, a),
             "build simultaneous edge writes");
   }
   expect(lco_build_czb(&build, edge, lco_constant(copy_block + 1)), "leave the edge");

   build = block_builder(&program, copy_block + 1);
   struct lco_index addr = lco_fixed(LCO_REG_VGPR, 0);
   struct lco_index desc = lco_fixed(LCO_REG_SGPR, 16);
   expect(lco_build_s_mov_b32(&build, predicate(0), launch) &&
          lco_build_store_v_buff_b32(&build, a, addr, desc, lco_constant(0)) &&
          lco_build_store_v_buff_b32(&build, b, addr, desc, lco_constant(4 * LCO_EVAL_LANES)) &&
          lco_build_store_v_buff_b32(&build, c, addr, desc, lco_constant(8 * LCO_EVAL_LANES)) &&
          lco_build_exit(&build), "store all three values under the launch mask");
   return program;
}

static void
check_masked_permutation(struct lco_program *program, bool rotate, bool sequential)
{
   const unsigned masks[] = {0, 0x55, 0xaa, 0xff};
   for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[7] = masks[m];
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
         state.vgpr[0][lane] = 4 * lane;

      expect(lco_eval_run(program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
         const bool active = masks[m] & (1u << lane);
         const uint32_t first = (rotate ? 200 : 300) + 4 * lane;
         const uint32_t second = (rotate ? 300 : 200) + 4 * lane;
         const uint32_t last = sequential ? first : 100 + 4 * lane;
         bool correct = state.memory[lane] == (active ? first : 100 + 4 * lane) &&
                state.memory[LCO_EVAL_LANES + lane] == (active ? second : 200 + 4 * lane) &&
                state.memory[2 * LCO_EVAL_LANES + lane] == (active ? last : 300 + 4 * lane);
         if (!correct) {
            fprintf(stderr, "rotate=%d ordered=%d mask=%x lane=%u got=%u,%u,%u\n",
                    rotate, sequential, masks[m], lane,
                    state.memory[lane], state.memory[LCO_EVAL_LANES + lane],
                    state.memory[2 * LCO_EVAL_LANES + lane]);
         }
         expect(correct, "all lanes retain the incoming or selected tuple");
      }
   }
}

void
test_mask_emit_parallel_swap(void)
{
   for (unsigned rotate = 0; rotate < 2; ++rotate) {
      for (unsigned sequential = 0; sequential < 2; ++sequential) {
         struct lco_program program = build_masked_permutation(rotate, sequential, false);
         struct lco_binary binary = {0};
         expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
         check_masked_permutation(&program, rotate, sequential);
         lco_binary_finish(&binary);
         lco_program_finish(&program);
      }
   }
}

void
test_mask_emit_places_merge_initializers(void)
{
   struct lco_program program = build_masked_permutation(true, false, true);
   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);

   expect(program.blocks[0]->instruction_count == 1 &&
             program.blocks[0]->instructions[0]->is_entry_capture,
          "merge values do not occupy registers in the unrelated entry block");
   bool copy = false;
   for (size_t i = 0; i < program.blocks[1]->instruction_count; ++i) {
      const struct lco_instr *ins = program.blocks[1]->instructions[i];
      copy |= ins->opcode == LCO_OPCODE_P_PARALLELCOPY3 &&
              lco_fixed_predicate_bit(ins->gate) == 1;
      expect(ins->opcode != LCO_OPCODE_V_SELECT_B32,
             "an edge transfer preserves the incoming lanes in its destinations");
   }
   expect(copy, "keep the masked permutation simultaneous through allocation");
   lco_program_finish(&program);
}

void
test_mask_emit_copies_tied_merge_input(void)
{
   struct lco_program program = new_program(2);
   const struct lco_index launch = lco_temp(&program, LCO_REG_SGPR);
   program.entry_exec = launch;
   const struct lco_index edge = mask_temp(&program);
   const struct lco_index accumulator = vector_temp(&program);
   const struct lco_index result = vector_temp(&program);
   const struct lco_index a = lco_fixed(LCO_REG_VGPR, 0);
   const struct lco_index b = lco_fixed(LCO_REG_VGPR, 1);
   struct lco_builder build = block_builder(&program, 0);
   struct lco_instr *capture = lco_build_s_mov_b32(&build, launch, predicate(0));
   expect(capture != NULL, "capture the launch mask");
   capture->is_entry_capture = true;
   expect(lco_build_p_copy(&build, accumulator, a) &&
          lco_build_s_and_b32(&build, edge, launch, lco_fixed(LCO_REG_SGPR, 7)),
          "initialize the accumulator and compute the edge mask");
   struct lco_instr *update = lco_build_p_copy(&build, accumulator, b);
   struct lco_instr *mac = lco_build_v_mac_f32(&build, result, a, b, accumulator);
   struct lco_instr *use = lco_build_v_mov_b32(&build, lco_fixed(LCO_REG_VGPR, 2), result);
   expect(update && mac && use && lco_build_czb(&build, edge, lco_constant(1)),
          "consume the updated accumulator under the same mask");
   update->gate = edge;
   mac->gate = edge;
   use->gate = edge;
   build = block_builder(&program, 1);
   expect(lco_build_v_mov_b32(&build, lco_fixed(LCO_REG_VGPR, 3), accumulator) &&
          lco_build_exit(&build), "observe the accumulator in all live lanes");

   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   const struct lco_block *entry = program.blocks[0];
   const struct lco_instr *copy = NULL;
   for (size_t i = 1; i < entry->instruction_count; ++i)
      if (entry->instructions[i] == mac)
         copy = entry->instructions[i - 1];
   expect(copy && copy->opcode == LCO_OPCODE_P_COPY &&
          copy->srcs[0].kind == LCO_INDEX_TEMP &&
          copy->srcs[0].value == accumulator.value &&
          copy->defs[0].kind == LCO_INDEX_TEMP &&
          mac->srcs[2].kind == LCO_INDEX_TEMP &&
          copy->defs[0].value == mac->srcs[2].value &&
          mac->gate.kind == LCO_INDEX_TEMP &&
          copy->gate.kind == mac->gate.kind &&
          copy->gate.reg_class == mac->gate.reg_class &&
          copy->gate.value == mac->gate.value,
          "the tied source uses a fresh copy in the MAC execution domain");
   lco_program_finish(&program);
}

/* Reassemble the six inputs of samp_c_d_o_w6, conditionally exchanging the
 * coordinate and array layer. Store the tuple so the oracle sees all members
 * without relying on a texture descriptor or filtering model. */
void
test_six_word_sampler_transfer(void)
{
   for (unsigned spill = 0; spill < 2; ++spill) {
      struct lco_program program = new_program(2);
      program.local_size[0] = LCO_EVAL_LANES;
      program.local_size[1] = program.local_size[2] = 1;
      const struct lco_index launch = lco_temp(&program, LCO_REG_SGPR);
      program.entry_exec = launch;
      const struct lco_index alias = mask_temp(&program);
      const struct lco_index edge = mask_temp(&program);
      struct lco_builder b = block_builder(&program, 0);
      struct lco_instr *capture = lco_build_s_mov_b32(&b, launch, predicate(0));
      expect(capture != NULL, "capture the invocation mask");
      capture->is_entry_capture = true;
      struct lco_index values[6], tuple[6];
      uint32_t victims[6];
      const struct lco_index id = lco_fixed(LCO_REG_VGPR, 0);
      for (unsigned i = 0; i < 6; ++i) {
         values[i] = vector_temp(&program);
         victims[i] = values[i].value;
         expect(lco_build_v_add_imm_u32(&b, values[i], id, lco_constant(100 * (i + 1))),
                "produce a different input for each tuple member and lane");
      }
      struct lco_instr *assemble = lco_ir_spill_assemble_group(
         &program, b.block, b.block->instruction_count, predicate(0), values, 6, tuple);
      expect(assemble && assemble->opcode == LCO_OPCODE_P_PARALLELCOPY6,
             "assemble the six sampler words in their exact window");
      expect(lco_build_s_mov_b32(&b, alias, launch) &&
             lco_build_s_and_b32(&b, edge, alias, lco_fixed(LCO_REG_SGPR, 20)) &&
             lco_build_s_mov_b32(&b, predicate(0), edge) &&
             lco_build_p_parallelcopy6(&b, tuple[0], tuple[1], tuple[2], tuple[3], tuple[4],
                                       tuple[5], tuple[0], tuple[1], tuple[2], tuple[3],
                                       tuple[5], tuple[4]) &&
             lco_build_czb(&b, edge, lco_constant(1)), "exchange the last two active words");
      b = block_builder(&program, 1);
      const struct lco_index addr = vector_temp(&program);
      expect(lco_build_s_mov_b32(&b, predicate(0), launch) &&
             lco_build_v_sll_b32(&b, addr, id, lco_constant(2)), "restore the output lanes");
      for (unsigned i = 0; i < 6; ++i)
         expect(lco_build_store_v_buff_b32(&b, tuple[i], addr, lco_fixed(LCO_REG_SGPR, 16),
                                           lco_constant(i * 4 * LCO_EVAL_LANES)),
                "observe every transferred word");
      expect(lco_build_exit(&b), "finish the tuple observation");

      char error[192] = {0};
      if (spill) {
         bool changed = false;
         struct lco_ir_spill_park_result parked = {0};
         expect(lco_ir_spill_program_victims(&program, LCO_REG_VGPR, victims, 6,
                                             LCO_EVAL_LANES, 0, &parked, &changed,
                                             error, sizeof(error)), error);
         expect(changed && parked.parked == 6 && parked.slots == 6,
                "park and reload each of the six distinct inputs");
      }
      struct lco_binary binary = {0};
      expect(lco_compile_program(&program, NULL, &binary) == LCO_SUCCESS, binary.error);
      const unsigned masks[] = {0, 0x55, 0xaa, 0xff};
      for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
         struct lco_eval state;
         lco_eval_init(&state, 0);
         state.sgpr[20] = masks[m];
         for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane)
            state.vgpr[0][lane] = lane;
         expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
         for (unsigned i = 0; i < 6; ++i) {
            for (unsigned lane = 0; lane < LCO_EVAL_LANES; ++lane) {
               const bool swap = i >= 4 && (masks[m] & BITFIELD_BIT(lane));
               const unsigned src = swap ? (i ^ 1) : i;
               expect(state.memory[i * LCO_EVAL_LANES + lane] == 100 * (src + 1) + lane,
                      "each active lane exchanges only the coordinate and layer");
            }
         }
      }
      lco_binary_finish(&binary);
      lco_program_finish(&program);
   }
   struct lco_program program = new_program(1);
   struct lco_builder b = block_builder(&program, 0);
   struct lco_index v[6];
   for (unsigned i = 0; i < ARRAY_SIZE(v); ++i)
      v[i] = lco_fixed(LCO_REG_VGPR, 1 + i);
   struct lco_instr *sample = lco_build_samp_c_d_o_w6(
      &b, lco_fixed(LCO_REG_VGPR, 12), lco_fixed(LCO_REG_VGPR, 13),
      lco_fixed(LCO_REG_VGPR, 14), lco_fixed(LCO_REG_VGPR, 15),
      v[0], v[1], v[2], v[3], v[4], v[5], lco_fixed(LCO_REG_SGPR, 16),
      lco_fixed(LCO_REG_SGPR, 24));
   struct lg200_instruction word;
   char error[192] = {0};
   expect(sample && lco_pack_instruction(sample, &word, error, sizeof(error)),
          "the sampler accepts the six consecutive words starting at v1");
   expect(lco_build_exit(&b), "finish the sampler program");
   struct lco_eval state;
   lco_eval_init(&state, 0);
   expect(!lco_eval_run(&program, &state) && state.unsupported &&
          state.unsupported_opcode == sample->opcode,
          "evaluation names the sampler that requires texture and descriptor state");
   sample->srcs[5].value++;
   expect(!lco_pack_instruction(sample, &word, error, sizeof(error)) && strstr(error, "consecutive"),
          "the sampler rejects a hole before its last member");
   lco_program_finish(&program);
}

/* Sweep the actual allocations, including optional work that can succeed
 * under pressure. A failed attempt must leave the input usable for a retry. */
void
test_mask_emit_retry(void)
{
   struct lco_program input = build_masked_permutation(false, false, false);
   bool saw_refusal = false;
   lco_alloc_accounting(true);
   for (unsigned nth = 1; ; ++nth) {
      struct lco_program program;
      expect(lco_program_clone(&input, &program), "copy the unmodified input");
      const size_t live = lco_alloc_live_blocks();
      const size_t before = lco_alloc_failure_count();
      char error[192];
      lco_alloc_fail_after(nth);
      const bool ok = lco_prepare_instruction_gates(&program, NULL, error, sizeof(error));
      lco_alloc_fail_after(0);
      const bool injected = lco_alloc_failure_count() != before;
      if (!ok) {
         saw_refusal = true;
         expect(injected && program.failure == LCO_FAILURE_OUT_OF_MEMORY &&
                error[0], "report the allocation failure");
         expect(lco_alloc_live_blocks() == live, "release the failed rewrite");
         expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
         expect(program.failure == LCO_FAILURE_NONE, "retry clears the failure");
      }
      check_masked_permutation(&program, false, false);
      lco_program_finish(&program);
      expect(lco_alloc_live_blocks() == 0, "release the retried program");
      if (!injected)
         break;
   }
   lco_alloc_accounting(false);
   expect(saw_refusal, "exercise a failed emission and retry");
   lco_program_finish(&input);
}

/* The join uses the same physical predicate as the partial assignment in its
 * predecessor, but after installing the complementary mask in that slot. */
static void
check_partial_write_at_join(const struct lco_program *program, bool missing_copy,
                            bool wrong_pj2)
{
   const uint32_t overwritten = UINT32_C(0x5a5aa5a5);
   const uint32_t untouched = UINT32_C(0xdeadbeef);
   const unsigned widths[] = {LCO_EVAL_LANES, LCO_EVAL_MAX_LANES};
   const uint32_t inputs[LCO_EVAL_MAX_LANES] = {0};
   for (unsigned w = 0; w < ARRAY_SIZE(widths); ++w) {
      for (unsigned skip = 0; skip <= 1; ++skip) {
         struct lco_eval state;
         lco_eval_init_lanes(&state, inputs, widths[w]);
         state.sgpr[6] = skip;
         state.sgpr[8] = overwritten;
         state.sgpr[9] = ~overwritten;
         state.mask[2] = overwritten;
         for (unsigned lane = 0; lane < widths[w]; ++lane) {
            state.vgpr[0][lane] = 4 * lane;
            state.vgpr[1][lane] = 1000 + lane;
            state.vgpr[2][lane] = 2000 + lane;
            state.vgpr[4][lane] = 3000 + lane;
            state.memory[lane] = untouched;
         }
         expect(lco_eval_run(program, &state), lco_eval_unsupported_name(&state));
         for (unsigned lane = 0; lane < widths[w]; ++lane) {
            const bool selected = !(overwritten & BITFIELD_BIT(lane));
            const uint32_t old_word = 1000 + lane;
            const uint32_t expected = selected ? old_word : untouched;
            const bool mismatch = wrong_pj2 || (missing_copy && selected);
            expect((state.memory[lane] != expected) == mismatch,
                   "join reads the correct lane of the reaching physical word");
         }
      }
   }
}

void
test_partial_write_at_join(void)
{
   struct lco_program program = new_program(3), optimized;
   const struct lco_index word = lco_fixed(LCO_REG_VGPR, 4);
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_v_mov_b32(&b, word, lco_fixed(LCO_REG_VGPR, 1)) &&
          lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, 6), lco_constant(2)),
          "copy the incoming lane values on both paths");
   b = block_builder(&program, 1);
   expect(lco_build_s_mov_b32(&b, predicate(1), lco_fixed(LCO_REG_SGPR, 8)),
          "install the mask of lanes being replaced");
   struct lco_instr *partial = lco_build_v_mov_b32(&b, word, lco_fixed(LCO_REG_VGPR, 2));
   expect(partial, "overwrite the selected half");
   partial->gate = lco_predicate(1);
   partial->gate = predicate(1);
   b = block_builder(&program, 2);
   expect(lco_build_s_mov_b32(&b, predicate(1), lco_fixed(LCO_REG_SGPR, 9)),
          "install the other half into the same predicate");
   struct lco_instr *store = lco_build_store_v_buff_b32(&b, word, lco_fixed(LCO_REG_VGPR, 0),
                                                      lco_fixed(LCO_REG_SGPR, 16), lco_constant(0));
   expect(store && lco_build_exit(&b), "observe just the surviving lanes at the join");
   store->gate = lco_predicate(1);
   store->gate = predicate(1);

   char error[192] = {0};
   check_partial_write_at_join(&program, false, false);
   expect(lco_program_clone(&program, &optimized) &&
          lco_post_ra_simplify(&optimized, true, error, sizeof(error)), error);
   check_partial_write_at_join(&optimized, false, false);
   lco_program_finish(&optimized);

   store->gate = lco_predicate(2);
   check_partial_write_at_join(&program, false, true);
   store->gate = lco_predicate(1);
   lco_free(program.blocks[0]->instructions[0]);
   lco_block_remove_instr_at(program.blocks[0], 0);
   check_partial_write_at_join(&program, true, false);
   lco_program_finish(&program);
}

void
test_mask_install_snapshot(void)
{
   struct lco_program program = new_program(1);
   struct lco_builder b = block_builder(&program, 0);
   const struct lco_index variable = mask_temp(&program);
   expect(lco_build_s_mov_b32(&b, variable, lco_fixed(LCO_REG_SGPR, 8)) &&
          lco_build_s_mov_b32(&b, predicate(0), variable) &&
          lco_build_s_mov_b32(&b, variable, lco_fixed(LCO_REG_SGPR, 9)) &&
          lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, 6), lco_constant(1)) &&
          lco_build_exit(&b), "overwrite the scalar home after the install");
   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   struct lco_eval state;
   lco_eval_init(&state, 0);
   state.sgpr[8] = 0x55;
   state.sgpr[9] = 0xaa;
   expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
   for (unsigned lane = 0; lane < state.lanes; ++lane)
      expect(state.vgpr[6][lane] == ((0x55u >> lane) & 1),
             "the gate reads the installed value even after its source changes");
   lco_program_finish(&program);
}

void
test_mask_refill_join(void)
{
   struct lco_program program = new_program(4);
   struct lco_index word = lco_temp(&program, LCO_REG_SGPR);
   word.value_id = lco_program_create_value(&program, &(struct lco_value){
      .file = LCO_REG_SGPR, .components = 1, .bits = 32, .align = 1,
      .temp = {word.value},
   });
   expect(word.value_id != 0, "record the scalar home");
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_cb(&b, lco_fixed(LCO_REG_SGPR, 15), lco_constant(2)), "branch to mask producer");
   for (unsigned arm = 1; arm <= 2; ++arm) {
      b = block_builder(&program, arm);
      expect(lco_build_s_mov_b32(&b, word, lco_fixed(LCO_REG_SGPR, 15 + arm)) &&
             lco_build_b(&b, lco_constant(3)), "define the incoming gate on this edge");
   }
   b = block_builder(&program, 3);
   struct lco_instr *use = lco_build_v_mov_imm_b32(&b, lco_fixed(LCO_REG_VGPR, 3), lco_constant(7));
   expect(use && lco_build_exit(&b), "use the merged gate");
   use->gate = word;
   char error[192] = {0};
   expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
   expect(use->gate.kind == LCO_INDEX_TEMP && use->gate.reg_class == LCO_REG_LANE_MASK,
          "the join keeps the shared virtual predicate");
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   for (unsigned arm = 1; arm <= 2; ++arm) {
      struct lco_block *block = program.blocks[arm];
      const struct lco_instr *fill = block->instructions[block->instruction_count - 2];
      expect(fill->is_gate_fill && fill->defs[0].kind == LCO_INDEX_TEMP &&
             fill->defs[0].value == use->gate.value, "both reaching fills define the join operand");
   }
   unsigned sgprs, vgprs;
   expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
   for (unsigned branch = 0; branch < 2; ++branch) {
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[15] = branch;
      state.sgpr[16] = 0x55;
      state.sgpr[17] = 0xaa;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < state.lanes; ++lane)
         expect(state.vgpr[3][lane] == (((branch ? 0xaa : 0x55) >> lane & 1) ? 7u : 0u),
                "join reads the lanes written on the executed edge");
   }
   lco_program_finish(&program);
}

void
test_mask_residency_boundary(void)
{
   /* Six disjoint predicate intervals in one block reuse the same slot. */
   {
      struct lco_program program = new_program(1);
      struct lco_builder b = block_builder(&program, 0);
      for (unsigned i = 0; i < 6; ++i) {
         struct lco_index mask = mask_temp(&program);
         expect(lco_build_s_or_b32(&b, mask, lco_fixed(LCO_REG_SGPR, 10 + i),
                                   lco_fixed(LCO_REG_SGPR, 20 + i)), "define a fresh mask");
         struct lco_instr *use = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, i),
                                                      lco_constant(1));
         expect(use != NULL, "build a single gated use");
         use->gate = mask;
      }
      char error[160] = {0};
      expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      expect(program.gate_stats.values == 6 && program.gate_stats.peak_live == 1 && !program.gate_stats.spills,
             "peak counts simultaneous predicate segments in the block");
      lco_program_finish(&program);
   }
   /* Four logical predicates die before any of the four explicit slot
    * definitions. Each half writes a different set of lanes. */
   {
      struct lco_program program = new_program(1);
      struct lco_builder b = block_builder(&program, 0);
      for (unsigned half = 0; half < 2; ++half) {
         struct lco_index mask[4];
         for (unsigned i = 0; i < 4; ++i) {
            mask[i] = half ? predicate(i) : mask_temp(&program);
            expect(lco_build_s_or_b32(&b, mask[i], lco_fixed(LCO_REG_SGPR, 8 + 4 * half + i),
                                      lco_constant(0)), "define four distinct bitmaps");
         }
         for (unsigned i = 0; i < 4; ++i) {
            struct lco_instr *use = lco_build_v_mov_b32(
               &b, lco_fixed(LCO_REG_VGPR, 4 * half + i), lco_constant(1));
            expect(use != NULL, "consume this half's bitmap");
            use->gate = mask[i];
         }
      }
      expect(lco_build_exit(&b), "finish fixed-slot lifetime fixture");
      char error[160] = {0};
      expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      expect(!program.gate_stats.spills && program.gate_stats.peak_live == 4,
             "subsequent physical definitions leave all four earlier slots available");
      unsigned sgprs, vgprs;
      expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned i = 0; i < 8; ++i)
         state.sgpr[8 + i] = 1u << i;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < 8; ++i)
         for (unsigned lane = 0; lane < state.lanes; ++lane)
            expect(state.vgpr[i][lane] == (lane == i), "each bitmap writes its own lane");
      lco_program_finish(&program);
   }
   /* A select condition can live directly in an unused predicate. Keep
    * p0 live as the launch gate, then occupy the other three slots to force
    * the same condition to retain its scalar home without a fill. */
   for (unsigned reserved = 0; reserved <= 3; reserved += 3) {
      struct lco_program program = new_program(1);
      struct lco_builder b = block_builder(&program, 0);
      for (unsigned slot = 1; slot <= reserved; ++slot)
         expect(lco_build_s_mov_b32(&b, predicate(slot), lco_fixed(LCO_REG_SGPR, 7 + slot)),
                "initialize explicit physical gates");
      struct lco_index data = mask_temp(&program);
      struct lco_instr *def = lco_build_s_and_b32(&b, data, predicate(0),
                                                   lco_fixed(LCO_REG_SGPR, 20));
      struct lco_instr *use = lco_build_v_select_b32(&b, lco_fixed(LCO_REG_VGPR, 0),
                                                      lco_constant(1), lco_constant(0), data);
      expect(def && use, "compute and read a bitmap only as select data");
      for (unsigned slot = 1; slot <= reserved; ++slot) {
         struct lco_instr *move = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, slot),
                                                       lco_constant(1));
         expect(move != NULL, "read every reserved gate after the select");
         move->gate = predicate(slot);
      }
      expect(lco_build_exit(&b), "finish data-only predicate fixture");
      char error[160] = {0};
      expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      expect(!program.gate_stats.fills && !program.gate_stats.spills && lco_gate_selector(use) == 0,
             "data residence preserves launch and costs no gate fills");
      expect(def->defs[0].kind == LCO_INDEX_TEMP &&
             use->srcs[2].kind == def->defs[0].kind && use->srcs[2].value == def->defs[0].value,
             "the producer and select share the available physical or scalar home");
      unsigned sgprs = 0, vgprs = 0;
      expect(lco_assign_registers(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(def->defs[0].kind == LCO_INDEX_FIXED &&
             !!lco_fixed_predicate_bit(def->defs[0]) == !reserved &&
             use->srcs[2].value == def->defs[0].value,
             "final placement chooses a free predicate or an ordinary scalar word");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      state.sgpr[20] = 0x92492492;
      for (unsigned slot = 1; slot <= reserved; ++slot)
         state.sgpr[7 + slot] = 1u << slot;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned lane = 0; lane < state.lanes; ++lane) {
         expect(state.vgpr[0][lane] == ((0x92492492u >> lane) & 1),
                "select reads the full condition bitmap");
         for (unsigned slot = 1; slot <= reserved; ++slot)
            expect(state.vgpr[slot][lane] == (lane == slot), "explicit gate retained its value");
      }
      lco_program_finish(&program);
   }
   {
      struct lco_program program = new_program(1);
      struct lco_builder b = block_builder(&program, 0);
      struct lco_work_budget work = {0};
      program.work = &work;
      for (unsigned group = 0; group < 80; ++group) {
         struct lco_index masks[5];
         for (unsigned i = 0; i < ARRAY_SIZE(masks); ++i) {
            masks[i] = mask_temp(&program);
            expect(lco_build_s_and_b32(&b, masks[i], predicate(0), lco_fixed(LCO_REG_SGPR, 20 + i)),
                   "define five overlapping gates");
         }
         for (unsigned i = 0; i < ARRAY_SIZE(masks); ++i) {
            struct lco_index sum = lco_fixed(LCO_REG_VGPR, 10);
            struct lco_instr *add = lco_build_v_add_imm_u32(&b, sum, sum, lco_constant(i + 1));
            expect(add != NULL, "accumulate under each gate");
            add->gate = masks[i];
         }
      }
      expect(lco_build_exit(&b), "finish independent gate conflicts");
      char error[192] = {0};
      unsigned sgprs, vgprs;
      expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect(work.used < 5, "batch the independent spills and short fill conflicts");
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned i = 0; i < 5; ++i)
         state.sgpr[20 + i] = 1u << i;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned i = 0; i < state.lanes; ++i)
         expect(state.vgpr[10][i] == (i < 5 ? 80 * (i + 1) : 0), "all gate groups preserve the lane sum");
      lco_program_finish(&program);
   }
   /* Two passes over the same sequence keep all values live together. */
   for (unsigned count = 3; count <= 5; ++count) {
      struct lco_program program = new_program(1);
      struct lco_builder b = block_builder(&program, 0);
      struct lco_index mask[5];
      for (unsigned i = 0; i < count; ++i) {
         mask[i] = mask_temp(&program);
         expect(lco_build_s_and_b32(&b, mask[i], predicate(0), lco_fixed(LCO_REG_SGPR, 20 + i)),
                "compute distinct logical masks");
      }
      for (unsigned pass = 0; pass < 2; ++pass) {
         for (unsigned i = 0; i < count; ++i) {
            const unsigned result = 10 + pass * count + i;
            struct lco_instr *select =
               lco_build_v_select_b32(&b, lco_fixed(LCO_REG_VGPR, result),
                                      lco_constant(1), lco_constant(0), mask[i]);
            expect(select != NULL, "revisit each mask before its lifetime ends");
            select->gate = mask[i];
         }
      }
      if (count > LCO_PREDICATE_COUNT) {
         for (unsigned i = 0; i < 16; ++i) {
            struct lco_instr *hot = lco_build_v_mov_b32(&b, lco_fixed(LCO_REG_VGPR, 30), lco_constant(1));
            expect(hot != NULL, "extend the most frequently read gate");
            hot->gate = mask[0];
         }
      }
      expect(lco_build_exit(&b), "end the residency fixture");
      char error[160] = {0};
      expect(lco_prepare_instruction_gates(&program, NULL, error, sizeof(error)), error);
      for (size_t i = 0; i < program.blocks[0]->instruction_count; ++i) {
         const struct lco_instr *instr = program.blocks[0]->instructions[i];
         if (instr->opcode == LCO_OPCODE_V_SELECT_B32)
            expect(instr->gate.kind == LCO_INDEX_TEMP, "prepare every competing gate for RA");
         expect(!instr->is_gate_fill, "defer residency splits until actual interference");
      }
      unsigned sgprs, vgprs;
      expect(lco_ra_place_prepared(&program, &sgprs, &vgprs, error, sizeof(error)), error);
      expect((program.gate_stats.spills > 0) == (count > LCO_PREDICATE_COUNT),
             "split only when simultaneous mandatory gates exceed capacity");
      expect(program.gate_stats.fills < 16, "keep the frequently read gate resident");
      if (count <= LCO_PREDICATE_COUNT) {
         unsigned selects = 0;
         for (size_t i = 0; i < program.blocks[0]->instruction_count; ++i) {
            const struct lco_instr *instr = program.blocks[0]->instructions[i];
            expect(instr->opcode != LCO_OPCODE_S_MOV_B32, "resident masks need no scalar copies");
            if (instr->opcode == LCO_OPCODE_V_SELECT_B32) {
               expect(instr->srcs[2].kind == LCO_INDEX_FIXED &&
                      instr->srcs[2].value == (unsigned)LCO_PREDICATE_BASE + lco_gate_selector(instr),
                      "select names the same resident mask as its gate");
               ++selects;
            }
         }
         expect(selects == 2 * count, "visit all resident mask conditions");
      }
      struct lco_eval state;
      lco_eval_init(&state, 0);
      for (unsigned i = 0; i < count; ++i)
         state.sgpr[20 + i] = 1u << i;
      expect(lco_eval_run(&program, &state), lco_eval_unsupported_name(&state));
      for (unsigned j = 0; j < 2 * count; ++j) {
         for (unsigned lane = 0; lane < state.lanes; ++lane)
            expect(state.vgpr[10 + j][lane] == (lane == j % count),
                   "the resident or reloaded predicate gates exactly its own lane");
      }
      lco_program_finish(&program);
   }
}
