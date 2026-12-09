/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Fold a constant displacement into the twelve-bit offset of a buffer access.
 *
 * Selection builds `v[i + k]` as `v_add.imm <addr>, <base>, 4k` followed by a
 * load whose own offset field is zero, because the offset operand is written
 * where the access is emitted rather than where the address is formed.  The
 * encoding already has room for it (UO12, and `offen` says the VGPR is a byte
 * offset), so the two words describe one address twice: one instruction per
 * access, plus a live address temporary that the allocator then has to keep
 * apart - which is what forces a wait between two otherwise independent
 * accesses (see lco_waitcnt.c's WAR on the address register).
 *
 * Folding here rather than in the selector keeps one rule for every producer:
 * selection, spilling and the lowering passes all emit the same shape.  The
 * rewrite is local and needs no CFG - a temporary with one definition and one
 * use, whose definition is an immediate add feeding the access. */

#include "lco_effects.h"
#include "lco_ir.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>

/* UO12 is the twelve-bit byte displacement of the buffer formats. */
#define LCO_BUFFER_OFFSET_MAX 0xfffu

/* The access formats that carry (base register, offset register, immediate).
 * The subword and formatted variants spell their operands differently but all
 * end in the same two: the address, then its displacement. */
static bool
is_buffer_access(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      return true;
   default:
      return false;
   }
}

/* The immediate add selection emits for an address.  Its result and its carry
 * are both dead once the displacement moves into the access, which is why the
 * pass requires a single use and lets DCE remove it. */
static bool
is_address_add(enum lco_opcode opcode)
{
   return opcode == LCO_OPCODE_V_ADD_IMM_U32;
}

bool
lco_fold_buffer_displacements(struct lco_program *program)
{
   if (!program || !program->next_temp)
      return true;

   struct lco_def_use summary = {0};
   bool out_of_memory = false;
   if (!lco_def_use_build(program, &summary, &out_of_memory)) {
      if (out_of_memory)
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      lco_def_use_finish(&summary);
      return !out_of_memory;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (!is_buffer_access(info->format) || instr->num_srcs < 3)
            continue;
         /* Every one of these formats spells (address, descriptor, immediate)
          * after its data operands, so the address is the third from the end
          * whatever the width: `data,,, addr, desc, imm`. */
         const unsigned address_index = instr->num_srcs - 3;
         const unsigned offset_index = instr->num_srcs - 1;
         struct lco_index address = instr->srcs[address_index];
         struct lco_index offset = instr->srcs[offset_index];
         if (address.kind != LCO_INDEX_TEMP || address.modifiers ||
             address.value >= summary.temp_count)
            continue;
         /* The displacement field has to be the constant it looks like. */
         if (offset.kind != LCO_INDEX_CONSTANT || offset.modifiers ||
             offset.value > LCO_BUFFER_OFFSET_MAX)
            continue;
         /* One definition, one use: anything else is a shared address, and
          * rewriting the access would leave the add behind for its other
          * readers. */
         const uint32_t def_begin = summary.def_start[address.value];
         const uint32_t def_end = summary.def_start[address.value + 1];
         const uint32_t use_begin = summary.use_start[address.value];
         const uint32_t use_end = summary.use_start[address.value + 1];
         if (def_end - def_begin != 1 || use_end - use_begin != 1)
            continue;
         const struct lco_def_use_ref def = summary.defs[def_begin];
         struct lco_instr *add = program->blocks[def.block]->instructions[def.instr];
         if (!is_address_add(add->opcode) || add->num_defs != 1 ||
             add->num_srcs != 2 || add->defs[0].kind != LCO_INDEX_TEMP ||
             add->defs[0].value != address.value)
            continue;
         /* The add has to run on exactly the lanes the access runs on.
          * Selection gates both with the same virtual mask value, so this is
          * an equality test rather than a dominance argument; a narrower gate
          * on the add would leave the other lanes reading base + 0, which is
          * the load's original address and not the one the source asked for. */
         if (add->gate.kind != instr->gate.kind ||
             add->gate.value != instr->gate.value ||
             add->gate.modifiers != instr->gate.modifiers ||
             add->gate.reg_class != instr->gate.reg_class)
            continue;
         const struct lco_index base = add->srcs[0];
         const struct lco_index displacement = add->srcs[1];
         if (base.kind != LCO_INDEX_TEMP || base.modifiers ||
             displacement.kind != LCO_INDEX_CONSTANT || displacement.modifiers)
            continue;
         const uint64_t folded = (uint64_t)offset.value + displacement.value;
         if (folded > LCO_BUFFER_OFFSET_MAX)
            continue;
         instr->srcs[address_index] = base;
         instr->srcs[offset_index] = lco_constant((uint32_t)folded);
      }
   }

   lco_def_use_finish(&summary);
   return true;
}
