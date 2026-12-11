/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_passes.h"
#include "lco_branch.h"
#include "lco_pack.h"
#include "lco_pack_internal.h"

#include <stdio.h>

/* Empty blocks share the PC of the next instruction. Select the last
 * block starting at or before pc, including when the consumer is reached
 * through several empty fall-through blocks. */
static enum lco_opcode
opcode_at_pc(const struct lco_program *program, size_t pc)
{
   size_t lo = 0, hi = program->block_count;
   while (lo + 1 < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (program->blocks[mid]->layout_start <= pc)
         lo = mid;
      else
         hi = mid;
   }
   const struct lco_block *block = program->blocks[lo];
   return block->instructions[pc - block->layout_start]->opcode;
}

bool
lco_resolve_branch(const struct lco_program *program, const struct lco_instr *instr,
                   const struct lco_branch_spec *branch, size_t address,
                   uint32_t *displacement, char *error, size_t error_size)
{
   if (instr->num_srcs <= branch->target_src)
      return lco_pack_error(error, error_size, "missing branch target");
   const struct lco_index target = instr->srcs[branch->target_src];
   if (target.kind != LCO_INDEX_CONSTANT || target.modifiers ||
       target.value >= program->block_count)
      return lco_pack_error(error, error_size, "invalid branch block");
   const size_t dest = program->blocks[target.value]->layout_start;
   if (dest >= program->layout_instructions)
      return lco_pack_error(error, error_size, "branch points past the code");
   const int64_t offset = lco_branch_offset(dest, address);
   if (!lco_branch_offset_fits(branch, offset))
      return lco_pack_error(error, error_size, "branch displacement exceeds its signed field");
   if (opcode_at_pc(program, dest) == LCO_OPCODE_PREFIX_TP4 ||
       (dest && opcode_at_pc(program, dest - 1) == LCO_OPCODE_PREFIX_TP4))
      return lco_pack_error(error, error_size,
                            "branch at PC %zu targets TP4 pair at PC %zu", address, dest);
   *displacement = (uint32_t)offset;
   return true;
}

bool
lco_layout_program(struct lco_program *program, char *error, size_t error_size)
{
   if (!program)
      return false;
   program->laid_out = false;
   size_t count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      if (block->instruction_count > SIZE_MAX / (LCO_INSTRUCTION_DWORDS * sizeof(uint32_t)) - count) {
         program->failure = LCO_FAILURE_SHADER_CODE_SIZE;
         return lco_pack_error(error, error_size, "binary size overflow");
      }
      block->layout_start = count;
      count += block->instruction_count;
   }
   program->layout_instructions = count;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if ((unsigned)instr->opcode >= LCO_OPCODE_COUNT) {
            program->failure = LCO_FAILURE_INVALID_IR;
            return lco_pack_error(error, error_size, "unknown opcode during layout");
         }
         if (instr->opcode == LCO_OPCODE_PREFIX_TP4) {
            const size_t pc = block->layout_start + i;
            const enum lco_opcode next = pc + 1 < count
               ? opcode_at_pc(program, pc + 1) : LCO_OPCODE_COUNT;
            if (next != LCO_OPCODE_V_MOV_B32 &&
                (program->stage != MESA_SHADER_FRAGMENT || next != LCO_OPCODE_V_SUB_F32)) {
               program->failure = LCO_FAILURE_INVALID_IR;
               return lco_pack_error(error, error_size,
                                     "TP4 at PC %zu requires an adjacent quad consumer", pc);
            }
         }
         const struct lco_branch_spec *branch =
            lco_branch_spec(lco_opcode_infos[instr->opcode].format);
         uint32_t offset;
         if (branch && !lco_resolve_branch(program, instr, branch, block->layout_start + i,
                                           &offset, error, error_size)) {
            program->failure = LCO_FAILURE_INVALID_IR;
            return false;
         }
      }
   }
   program->failure = LCO_FAILURE_NONE;
   program->laid_out = true;
   return true;
}
