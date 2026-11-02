/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* The emission half of the mask model.
 *
 * The fixtures are the shape the selector emits - a region entry is
 * "p0 = s_mov_b32 V" and every region value is an ordinary lane-mask
 * temporary - and the tests pin what the emitter must turn them into: no
 * installs, one "pN = s_mov_b32 V" per materialized value, and PJ2 naming the
 * value each instruction runs under.  The refusal tests pin the other half of
 * the contract: a shape the emitter does not describe fails with a message and
 * leaves the program untouched. */

#include "lco_builder.h"
#include "lco_mask.h"

#include "lco_test_util.h"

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

static bool
writes_predicate(const struct lco_program *program, unsigned slot)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_FIXED &&
                def.reg_class == LCO_REG_LANE_MASK &&
                def.value == LCO_PREDICATE_BASE + slot)
               return true;
         }
      }
   }
   return false;
}

static unsigned
count_opcode(const struct lco_program *program, enum lco_opcode opcode)
{
   unsigned count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == opcode)
            ++count;
   }
   return count;
}

static bool
same_index(const struct lco_index *a, const struct lco_index *b)
{
   return a->kind == b->kind && a->reg_class == b->reg_class &&
          a->value == b->value;
}

/* Follow the single-source copies the emitter builds around a value's mask: the
 * value's predicate slot copy and the lane-mask read the select takes from it.
 * Returns the index the chain starts from. */
static struct lco_index
resolve_copy_chain(const struct lco_program *program, struct lco_index index)
{
   for (unsigned steps = 0; steps < 32; ++steps) {
      const struct lco_instr *def = NULL;
      for (size_t b = 0; b < program->block_count && !def; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            if (instr->opcode == LCO_OPCODE_S_MOV_B32 && instr->num_defs == 1 &&
                instr->num_srcs == 1 && same_index(&instr->defs[0], &index)) {
               def = instr;
               break;
            }
         }
      }
      if (!def)
         break;
      index = def->srcs[0];
   }
   return index;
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

void
test_mask_emit_if(void)
{
   struct lco_program program = new_program(4);
   struct lco_index then_value, else_value;
   build_diamond(&program, &then_value, &else_value);

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.installs == 3, "three installs in, none out");
   expect(stats.values == 3, "the live mask and two region values");
   /* Both arm masks are produced in the branch block, and the instruction that
    * produces each one writes its register, so both own a register from there
    * and the live mask keeps its own until the merge: three registers, and no
    * copy at all.  Waiting for the first use of each arm instead would let them
    * share one register at the price of two copies, which is why the emitter
    * only falls back to copies when computing in place costs a spill. */
   expect(stats.slots == 3, "each region mask owns a register");
   expect(!writes_predicate(&program, 0), "no install survived");
   expect(count_opcode(&program, LCO_OPCODE_S_MOV_B32) == 0,
          "no copy: every mask is computed where it lives");

   expect(first_vector(&program, 1) &&
             same_index(&first_vector(&program, 1)->exec_domain, &then_value),
          "the then arm runs under the then value");
   expect(first_vector(&program, 2) &&
             same_index(&first_vector(&program, 2)->exec_domain, &else_value),
          "the else arm runs under the else value");
   expect(first_vector(&program, 1)->pj2 != first_vector(&program, 2)->pj2,
          "and the two values live in different registers");
   expect(first_vector(&program, 3) && first_vector(&program, 3)->pj2 == 0,
          "the merge runs under the live mask");

   lco_program_finish(&program);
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
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);

   struct lco_instr *victim = (struct lco_instr *)first_vector(&program, 1);
   expect(victim != NULL, "the arm has an instruction to break");
   const uint8_t correct = victim->pj2;
   victim->pj2 = correct == 0 ? 1 : 0;
   expect(!lco_validate_program(&program, false, error, sizeof(error)),
          "a selector that does not name the value's register is rejected");
   expect(strstr(error, "but selects") != NULL, "and says what it saw");
   victim->pj2 = correct;
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   lco_program_finish(&program);
}

/* An install in the middle of a block: the instructions before it keep the
 * incoming value, the ones after it run under the new one. */
void
test_mask_emit_mid_block(void)
{
   struct lco_program program = new_program(1);
   const struct lco_index cond = mask_temp(&program);
   const struct lco_index value = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_and_b32(&b, cond, predicate(0), predicate(0)) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_s_and_b32(&b, value, predicate(0), cond) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), value) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the block");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   const struct lco_block *block = program.blocks[0];
   /* The register the region value lives in: the instruction that produces it
    * was rewritten to write that register instead of the temporary. */
   unsigned region_reg = LCO_PREDICATE_COUNT;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_S_AND_B32 || instr->num_defs != 1)
         continue;
      const struct lco_index def = instr->defs[0];
      if (def.kind == LCO_INDEX_FIXED &&
          def.reg_class == LCO_REG_LANE_MASK && def.value >= LCO_PREDICATE_BASE)
         region_reg = def.value - LCO_PREDICATE_BASE;
   }
   (void)value;
   /* The live mask is dead after the instruction before the install, so its
    * register comes back: all four registers are usable, and the allocation is
    * what decides - not an emitter convention that keeps one for the entry. */
   expect(region_reg == 0, "the region value reuses the parent's register");
   unsigned seen = 0;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (instr->opcode != LCO_OPCODE_V_MOV_B32)
         continue;
      if (seen == 0) {
         const struct lco_index parent = predicate(0);
         expect(same_index(&instr->exec_domain, &parent),
                "the instruction before the install keeps the parent value");
         expect(instr->pj2 == 0, "the parent value lives in p0");
      } else {
         expect(same_index(&instr->exec_domain, &value),
                "the instruction after it runs under the region value");
         expect(instr->pj2 == region_reg,
                "and names the register the emitter filled");
      }
      ++seen;
   }
   expect(seen == 2, "both vector instructions are still there");
   lco_program_finish(&program);
}

/* Five region values, all live at once: four of them fit the file and the
 * fifth does not.  The emitter has to give the fifth a register at each
 * instruction it gates (filling it right before), not refuse the program and
 * not make every other value pay a copy per instruction. */
void
test_mask_emit_spills_fifth_value(void)
{
   struct lco_program program = new_program(1);
   struct lco_index value[5];
   for (unsigned i = 0; i < 5; ++i)
      value[i] = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder builder = block_builder(&program, 0);
   expect(lco_build_v_mov_imm_b32(&builder, v1, lco_constant(0)) != NULL,
          "define the vector moves' source");
   for (unsigned i = 0; i < 5; ++i)
      expect(lco_build_s_and_b32(&builder, value[i], predicate(0),
                                 lco_fixed(LCO_REG_SGPR, i + 1)) != NULL,
             "define every region value");
   /* Every value gates one instruction before and one after the others, so the
    * five live ranges all overlap and one of them cannot have a register. */
   for (unsigned i = 0; i < 5; ++i)
      expect(lco_build_s_mov_b32(&builder, predicate(0), value[i]) != NULL &&
                lco_build_v_mov_b32(&builder, v0, v1) != NULL,
             "first use of every value");
   for (unsigned i = 0; i < 5; ++i)
      expect(lco_build_s_mov_b32(&builder, predicate(0), value[i]) != NULL &&
                lco_build_v_mov_b32(&builder, v0, v1) != NULL,
             "second use of every value");
   expect(lco_build_exit(&builder) != NULL, "exit");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(!stats.fallback,
          "five values are spilled, not copied before every instruction");
   expect(stats.spilled_values == 2, "two values lose their register");
   expect(stats.slots == LCO_PREDICATE_COUNT, "the file is full");
   /* One fill per use, except where one register stays quiet between two uses
    * of the same value: then one fill serves both. */
   expect(stats.fills == 3,
          "a spilled value costs one fill per use, not one per instruction");
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
   lco_program_finish(&program);
}

/* Any of the four registers may hold the mask an instruction runs under: the
 * selector's in-place form ("p0 = s_andn2 p0, %cond") is one spelling, not a
 * requirement.  A recomputation into p2 makes everything after it run under p2
 * - the instruction stays in the stream, because it *is* the definition. */
void
test_mask_emit_installs_into_any_register(void)
{
   struct lco_program program = new_program(1);
   const struct lco_index cond = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_v_mov_imm_b32(&b, v1, lco_constant(0)) != NULL &&
             lco_build_s_mov_imm_b32(&b, cond, lco_constant(0x0000ffff)) != NULL &&
             lco_build_s_andn2_b32(&b, predicate(2), predicate(0), cond) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "narrow the mask into p2");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.computed_installs == 1,
          "the recomputation is an install, and it stays");
   expect(count_opcode(&program, LCO_OPCODE_S_ANDN2_B32) == 1,
          "the instruction that produces the mask is the definition");
   expect(first_vector(&program, 0) && first_vector(&program, 0)->pj2 == 2,
          "everything after it runs under p2");
   expect(lco_validate_program(&program, false, error, sizeof(error)), error);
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
   struct lco_mask_emit_stats stats;
   expect(!lco_mask_emit(&program, &stats, error, sizeof(error)),
          "a copy that writes two mask registers is not an install");
   expect(strstr(error, "mask registers") != NULL,
          "the message says what it saw");
   expect(program.blocks[0]->instruction_count == 4, "nothing was rewritten");
   lco_program_finish(&program);
}

/* A program without regions needs no rewrite: every instruction stays under
 * the live mask, and the byte stream is the one the selector produced. */
void
test_mask_emit_without_regions(void)
{
   struct lco_program program = new_program(1);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the block");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.installs == 0 && stats.values == 1 && stats.slots == 1,
          "the live mask is the only value");
   expect(program.blocks[0]->instruction_count == 2, "no instruction added");
   expect(first_vector(&program, 0)->pj2 == 0, "everything stays under p0");
   lco_program_finish(&program);
}

/* The whole-quad shape the selector emits for a fragment shader that needs
 * helper lanes: the entry pair captures the exact mask and widens the live one,
 * the body runs under the widened mask, and the exit recomputes the exact mask
 * in place.  Both are installs that *compute* p0 rather than copies the
 * emitter can move: they stay in the stream where they are, and everything
 * after them runs under p0 (PJ2 = 0). */
void
test_mask_emit_whole_quad(void)
{
   struct lco_program program = new_program(1);
   const struct lco_index exact = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_mov_b32(&b, exact, predicate(0)) != NULL,
          "capture the exact mask");
   expect(lco_build_s_wqm_b32(&b, predicate(0), exact) != NULL,
          "widen the live mask");
   expect(lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_s_and_b32(&b, predicate(0), exact, exact) != NULL &&
             lco_build_exit(&b) != NULL,
          "emit the body and the restore");
   program.uses_wqm = true;

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.computed_installs == 2 && stats.installs == 0,
          "both mask writes are recomputed in place, not copied");
   expect(count_opcode(&program, LCO_OPCODE_S_WQM_B32) == 1 &&
             count_opcode(&program, LCO_OPCODE_S_AND_B32) == 1,
          "the pair stays in the stream");
   const struct lco_instr *body = first_vector(&program, 0);
   expect(body->pj2 == 0, "the body runs under the widened live mask");
   lco_program_finish(&program);
}

/* A copy the region itself consumes needs no merge: every read of its value
 * runs under the same mask, after the copy, so the lanes a gated write clears
 * are exactly the lanes that never read it.  It stays a masked write, which
 * the lowering turns into a gated move.
 *
 * This is not a micro-optimization: each unnecessary merge costs a select, a
 * copy of the old value and an entry move, and the entry move is live across
 * the whole entry block.  On the branched 260-value pressure fixture (one if)
 * merging the 179 copies for the arm's 64-bit scratch addresses doubled the
 * pre-RA program to 3695 instructions, which no allocation could place. */
void
test_mask_emit_keeps_region_local_copies(void)
{
   struct lco_program program = new_program(2);
   const struct lco_index parent = mask_temp(&program);
   const struct lco_index cond = mask_temp(&program);
   const struct lco_index then_mask = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_and_b32(&b, parent, predicate(0), predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, cond, parent, predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, then_mask, parent, cond) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), then_mask) != NULL &&
             lco_build_czb(&b, then_mask, lco_constant(1)) != NULL,
          "branch block");

   b = block_builder(&program, 1);
   expect(lco_build_p_copy(&b, v0, v1) != NULL &&
             lco_build_v_mov_b32(&b, v1, v0) != NULL &&
             lco_build_exit(&b) != NULL,
          "then arm: the copy's value is only read inside the region");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(count_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 0,
          "a copy the region consumes is not merged");
   expect(count_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 0,
          "and needs no definition at entry");
   const struct lco_block *arm = program.blocks[1];
   const struct lco_instr *copy = NULL;
   for (size_t i = 0; i < arm->instruction_count; ++i)
      if (arm->instructions[i]->opcode == LCO_OPCODE_P_COPY)
         copy = arm->instructions[i];
   expect(copy != NULL, "the copy is still a copy");
   /* ... but it is still per-lane data: the move the lowering builds from it
    * inherits this selector.  The region value is the only mask this program
    * gates anything with - the live mask gates nothing once the install is
    * gone - so the allocation gives it the lowest register, p0. */
   expect(same_index(&copy->exec_domain, &then_mask),
          "the copy runs under the region mask");
   expect(copy->pj2 == 0, "the region value lives in p0");
   lco_program_finish(&program);
}

/* A copy converts as a whole, so every destination of it needs the entry zero
 * move - including one that only copies itself ("%b = %b" in a loop
 * preheader).  Without it the select reads a destination no instruction
 * wrote. */
void
test_mask_emit_merge_init_covers_copy_destinations(void)
{
   struct lco_program program = new_program(2);
   const struct lco_index cond = mask_temp(&program);
   const struct lco_index parent = mask_temp(&program);
   const struct lco_index outer = mask_temp(&program);
   const struct lco_index a = vector_temp(&program);
   const struct lco_index self = vector_temp(&program);
   const struct lco_index src = vector_temp(&program);
   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_mov_imm_b32(&b, cond, lco_constant(0x0000ffff)) != NULL &&
             lco_build_s_and_b32(&b, parent, predicate(0), cond) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), parent) != NULL &&
             lco_build_p_parallelcopy2(&b, a, self, src, self) != NULL &&
             lco_build_czb(&b, parent, lco_constant(1)) != NULL,
          "emit the region copy with a self destination");

   /* Both destinations are read after the region, under a mask that is not the
    * copy's: that is what forces the merge (a copy the region consumes keeps
    * its masked write; see test_mask_emit_keeps_region_local_copies). */
   b = block_builder(&program, 1);
   expect(lco_build_s_and_b32(&b, outer, parent, predicate(0)) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), outer) != NULL &&
             lco_build_v_mov_b32(&b, src, a) != NULL &&
             lco_build_v_mov_b32(&b, src, self) != NULL &&
             lco_build_exit(&b) != NULL,
          "read both destinations after the region");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(count_opcode(&program, LCO_OPCODE_V_SELECT_B32) == 2,
          "both destinations become selects");
   expect(count_opcode(&program, LCO_OPCODE_V_MOV_IMM_B32) == 2,
          "both destinations get a definition at entry");
   lco_program_finish(&program);
}
/* The loop template the selector emits for a per-lane break.  The loop's value
 * (pending_mask) is one temporary with a definition in the preheader, one where
 * the header test narrows it and one inside the break arm; each definition has
 * to refill the register, or the second iteration reads the first one's value.
 * The break arm runs under the broken lanes, the continuation under the rest,
 * and the exit restores the live mask. */
void
test_mask_emit_loop_break(void)
{
   struct lco_program program = new_program(6);
   const struct lco_index entry = mask_temp(&program);
   const struct lco_index pending = mask_temp(&program);
   const struct lco_index done = mask_temp(&program);
   const struct lco_index body = mask_temp(&program);
   const struct lco_index brk = mask_temp(&program);
   const struct lco_index cont = mask_temp(&program);
   const struct lco_index narrow = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_mov_b32(&b, entry, predicate(0)) != NULL &&
             lco_build_p_copy(&b, pending, entry) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_b(&b, lco_constant(1)) != NULL,
          "preheader: the loop value starts as the live mask");

   b = block_builder(&program, 1);
   expect(lco_build_s_and_b32(&b, done, pending, predicate(0)) != NULL &&
             lco_build_s_andn2_b32(&b, body, pending, done) != NULL &&
             lco_build_p_copy(&b, pending, body) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), pending) != NULL &&
             lco_build_czb(&b, pending, lco_constant(5)) != NULL,
          "header: narrow the loop value by the lanes that are done");

   b = block_builder(&program, 2);
   expect(lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_s_and_b32(&b, brk, pending, predicate(0)) != NULL &&
             lco_build_s_andn2_b32(&b, cont, pending, predicate(0)) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), brk) != NULL &&
             lco_build_czb(&b, brk, lco_constant(4)) != NULL,
          "body: split the loop value into the lanes that break and the rest");

   b = block_builder(&program, 3);
   /* The break arm ends in "czb pending, exit" and falls through into the
    * continue block, exactly as the selector emits it: an extra branch would
    * give the block two terminators. */
   expect(lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_s_andn2_b32(&b, narrow, pending, brk) != NULL &&
             lco_build_p_copy(&b, pending, narrow) != NULL &&
             lco_build_czb(&b, pending, lco_constant(5)) != NULL,
          "break arm: remove the broken lanes from the loop value");

   b = block_builder(&program, 4);
   expect(lco_build_s_mov_b32(&b, predicate(0), cont) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_b(&b, lco_constant(1)) != NULL,
          "continue: the rest of the iteration and the latch");

   b = block_builder(&program, 5);
   expect(lco_build_s_mov_b32(&b, predicate(0), entry) != NULL &&
             lco_build_v_mov_b32(&b, v0, v1) != NULL &&
             lco_build_exit(&b) != NULL,
          "exit: restore the live mask");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.values == 4, "the live mask and the three loop values");
   /* The loop value is defined three times, so it is a variable the selector
    * updates in place: it cannot be computed into a register (there is no one
    * definition to rewrite), and it costs one copy per definition.  The two
    * masks the body splits off are computed into registers. */
   expect(stats.slots == 3, "the loop value keeps one register to itself");
   expect(stats.fills == 3, "one copy per definition of the loop value");
   expect(stats.spilled_values == 0 && !stats.fallback,
          "the loop needs neither a spill nor a copy per use");
   expect(!writes_predicate(&program, 0), "no install survived");

   /* One copy per definition of the loop value and nothing else: the two masks
    * the body splits off are computed into their registers. */
   unsigned pending_copies = 0, slot_copies = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_S_MOV_B32 || instr->num_defs != 1 ||
             instr->defs[0].reg_class != LCO_REG_LANE_MASK ||
             instr->defs[0].kind != LCO_INDEX_FIXED)
            continue;
         ++slot_copies;
         if (instr->srcs[0].kind == LCO_INDEX_TEMP &&
             instr->srcs[0].value == pending.value)
            ++pending_copies;
      }
   }
   expect(pending_copies == 3, "the loop value is refilled at every definition");
   expect(slot_copies == 3, "three refills, no region copy");

   /* Where each of the three masks ended up: the loop value from the copies
    * that refill it, the two the body splits off from the definitions that
    * were rewritten to write their register. */
   unsigned loop_reg = LCO_PREDICATE_COUNT;
   unsigned brk_reg = LCO_PREDICATE_COUNT;
   unsigned cont_reg = LCO_PREDICATE_COUNT;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_index def = instr->defs[0];
         const bool fixed = instr->num_defs == 1 &&
                            def.kind == LCO_INDEX_FIXED &&
                            def.reg_class == LCO_REG_LANE_MASK &&
                            def.value >= LCO_PREDICATE_BASE &&
                            def.value < LCO_PREDICATE_END;
         if (!fixed)
            continue;
         const unsigned reg = def.value - LCO_PREDICATE_BASE;
         if (instr->opcode == LCO_OPCODE_S_MOV_B32 && instr->num_srcs == 1 &&
             same_index(&instr->srcs[0], &pending))
            loop_reg = reg;
         if (instr->opcode == LCO_OPCODE_S_AND_B32 && brk_reg >= LCO_PREDICATE_COUNT)
            brk_reg = reg;
         if (instr->opcode == LCO_OPCODE_S_ANDN2_B32 &&
             cont_reg >= LCO_PREDICATE_COUNT)
            cont_reg = reg;
      }
   }
   expect(loop_reg < LCO_PREDICATE_COUNT && brk_reg < LCO_PREDICATE_COUNT &&
             cont_reg < LCO_PREDICATE_COUNT,
          "all three loop masks have a register");

   expect(first_vector(&program, 2) && first_vector(&program, 2)->pj2 == loop_reg,
          "the body runs under the loop value");
   expect(first_vector(&program, 3) && first_vector(&program, 3)->pj2 == brk_reg &&
             same_index(&first_vector(&program, 3)->exec_domain, &brk),
          "the break arm runs under the broken lanes");
   expect(first_vector(&program, 4) && first_vector(&program, 4)->pj2 == cont_reg &&
             same_index(&first_vector(&program, 4)->exec_domain, &cont),
          "the continuation runs under the rest");
   expect(first_vector(&program, 5) && first_vector(&program, 5)->pj2 == 0,
          "the exit is back on the live mask");

   lco_program_finish(&program);
}

/* A value copy inside a region is per-lane data: it has to run under the
 * region's mask like any vector instruction, and the lowering hands that
 * selector to the move it builds (lco_ssa_elimination). */
void
test_mask_emit_gates_value_copies(void)
{
   struct lco_program program = new_program(2);
   const struct lco_index parent = mask_temp(&program);
   const struct lco_index cond = mask_temp(&program);
   const struct lco_index then_mask = mask_temp(&program);
   const struct lco_index v0 = vector_temp(&program);
   const struct lco_index v1 = vector_temp(&program);

   struct lco_builder b = block_builder(&program, 0);
   expect(lco_build_s_and_b32(&b, parent, predicate(0), predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, cond, parent, predicate(0)) != NULL &&
             lco_build_s_and_b32(&b, then_mask, parent, cond) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), then_mask) != NULL &&
             lco_build_czb(&b, then_mask, lco_constant(1)) != NULL,
          "branch block");

   b = block_builder(&program, 1);
   /* The copy needs a reader, or the emitter drops it as dead before the test
    * can look at its lowering.  The read has to run under a mask other than the
    * copy's, or the value counts as consumed by the region and stays a masked
    * write (see test_mask_emit_keeps_region_local_copies): restoring the parent
    * mask is what makes it live out of the region. */
   expect(lco_build_p_copy(&b, v0, v1) != NULL &&
             lco_build_s_mov_b32(&b, predicate(0), parent) != NULL &&
             lco_build_v_mov_b32(&b, v1, v0) != NULL &&
             lco_build_exit(&b) != NULL,
          "then arm: copy per-lane data, then read it after the region");

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   const struct lco_block *arm = program.blocks[1];
   const struct lco_instr *select = NULL;
   for (size_t i = 0; i < arm->instruction_count; ++i) {
      const struct lco_instr *instr = arm->instructions[i];
      expect(instr->opcode != LCO_OPCODE_P_COPY,
             "a region copy is a merge, not a masked write");
      if (instr->opcode == LCO_OPCODE_V_SELECT_B32)
         select = instr;
   }
   /* A mask-gated write clears the lanes outside the mask, so the merge has to
    * select: the mask is an operand, and the select itself runs for every
    * lane. */
   expect(select != NULL, "the merge is built with a select");
   /* The region's mask lives in a lane-mask register (the allocation put it
    * there), and the select's condition operand names that register - not the
    * live mask p0, and not a temporary copy of it: the select must commit
    * exactly the lanes the region covers. */
   expect(select->num_srcs == 3 && select->srcs[2].kind == LCO_INDEX_FIXED &&
             select->srcs[2].reg_class == LCO_REG_LANE_MASK &&
             select->srcs[2].value >= LCO_PREDICATE_BASE &&
             select->srcs[2].value < LCO_PREDICATE_END,
          "the select reads the region mask's register");
   /* ... and that register is where the region's mask is computed, not the
    * live mask: the select must commit exactly the lanes the region covers. */
   bool computed_there = false;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (same_index(&instr->defs[d], &select->srcs[2]))
               computed_there = true;
      }
   }
   expect(computed_there,
          "the region mask is computed into the register the select reads");
   (void)then_mask;
   expect(select->pj2 == 0, "the select itself is not mask-gated");
   lco_program_finish(&program);
}


/* The mask emitter names the execution domain as a *value* on every
 * instruction it gates, next to the physical slot.  The slot is where the value
 * happened to land; the value is what a later allocator can move, and what the
 * validator checks so the fact cannot rot away silently. */
void
test_mask_emit_names_the_execution_domain(void)
{
   struct lco_program program = new_program(4);
   struct lco_index then_value, else_value;
   build_diamond(&program, &then_value, &else_value);

   char error[192] = {0};
   struct lco_mask_emit_stats stats;
   expect(lco_mask_emit(&program, &stats, error, sizeof(error)), error);
   expect(stats.gated > 0, "the emitter gated instructions");

   /* Every instruction that carries the slot also carries the value: the slot
    * is where the mask landed, the value is what it was. */
   unsigned gated = 0;
   for (size_t b = 0; b < program.block_count; ++b) {
      const struct lco_block *block = program.blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->pj2 == 0)
            continue;
         ++gated;
         expect(instr->exec_domain.reg_class == LCO_REG_LANE_MASK ||
                   instr->exec_domain.reg_class == LCO_REG_SGPR,
                "a gated instruction names its execution domain");
      }
   }
   expect(gated > 0, "the gated instructions survive the rebuild");
   lco_program_finish(&program);
}
