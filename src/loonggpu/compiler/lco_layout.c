/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_passes.h"
#include "lco_debug.h"
#include "lco_pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>


bool
lco_layout_program(struct lco_program *program, char *error, size_t error_size)
{
   if (!program)
      return false;

   size_t *block_start = calloc(program->block_count, sizeof(*block_start));
   if (program->block_count && !block_start) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }

   size_t address = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      block_start[b] = address;
      /* The main compile path guards this quantity; without the guard a
       * program whose blocks together exceed the address space would wrap and
       * lay instructions out at overlapping offsets. */
      const size_t bytes = program->blocks[b]->instruction_count *
                           LCO_INSTRUCTION_DWORDS * sizeof(uint32_t);
      if (bytes > SIZE_MAX - address) {
         free(block_start);
         if (error && error_size)
            snprintf(error, error_size, "binary size overflow");
         return false;
      }
      address += bytes;
   }

   bool ok = true;
   /* Read the dump switch once rather than per branch instruction. */
   const bool dump_cfg = lco_debug_enabled(LCO_DEBUG_CFG);
   for (size_t b = 0; ok && b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      size_t instr_address = block_start[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->format == LCO_FORMAT_BRANCH_X32 ||
             info->format == LCO_FORMAT_BRANCH_X40) {
            const bool x40 = info->format == LCO_FORMAT_BRANCH_X40;
            /* X40 keeps the condition in srcs[0] and the target in srcs[1], so
             * it needs both operands; with num_srcs == 1 the read would fall
             * through the zero-initialised slot and only fail later on the kind
             * check. */
            const unsigned required_srcs = x40 ? 2 : 1;
            const struct lco_index *target_src =
               x40 ? &instr->srcs[1] : &instr->srcs[0];
            if (instr->num_srcs < required_srcs ||
                target_src->kind != LCO_INDEX_CONSTANT ||
                target_src->value >= program->block_count ||
                target_src->modifiers) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "branch target is not a valid block index");
               ok = false;
               break;
            }
            const size_t target = block_start[target_src->value];
            /* LG200 branch offsets count 8-byte instructions relative to the
             * instruction after the branch. */
            const int64_t offset =
               ((int64_t)target - (int64_t)instr_address - 8) / 8;
            if (dump_cfg)
               fprintf(stderr, "loong: layout b=%zu i=%zu blk=%u target=%zu addr=%zu off=%ld\n",
                       b, i, target_src->value, target,
                       instr_address, (long)offset);
            /* The X32/X40 branch field holds a signed instruction offset.
             * Check the range here: once the value is stored as a uint32 the
             * pack-time width check can no longer see a truncated offset. */
            const bool x32 = info->format == LCO_FORMAT_BRANCH_X32;
            const int64_t limit = x32 ? INT32_MAX
                                      : (INT64_C(1) << 39) - 1;
            if (offset > limit || offset < -limit - 1) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "branch offset %ld does not fit the %s field",
                           (long)offset, x32 ? "X32" : "X40");
               ok = false;
               break;
            }
            if (x32)
               instr->srcs[0].value = (uint32_t)(int64_t)offset;
            else
               instr->srcs[1].value = (uint32_t)(int64_t)offset;
         }
         instr_address += LCO_INSTRUCTION_DWORDS * sizeof(uint32_t);
      }
   }

   free(block_start);
   return ok;
}

