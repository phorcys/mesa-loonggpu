/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Fold the 64-bit carry chain into the carry-gate instruction.
 *
 * The int64 lowering materialises the carry as a 0/1 value before adding it:
 *
 *    %lo:v, %mask:p = v_add_u32     alo, blo      ; lane-mask carry out
 *    %one:v         = v_mov_imm_b32 0x00000001
 *    %zero:v        = v_mov_b32     0x00000000
 *    %carry:v       = v_select_b32  %one, %zero, %mask
 *    %part:v, %m:p  = v_add_i32     ahi, bhi
 *    %hi:v,   %m:p  = v_add_i32     %carry, %part
 *
 * v_addc_u32 adds one when its gate operand's low 30 bits are all ones, and a
 * lane mask is 0 or all ones, so the same arithmetic is two instructions:
 *
 *    %lo:v, %mask:p = v_add_u32     alo, blo
 *    %hi:v          = v_addc_u32    ahi, bhi, %mask
 *
 * The gate is the low half's carry-out taken straight from the field the plain
 * add writes it to, so the carry never becomes a value: three instructions and
 * two constant materialisations disappear.
 *
 * LCO_NO_ADDC_GATE=1 disables the fold.
 */

#include "lco_flags.h"
#include "lco_ir.h"
#include "lco_opcodes.h"
#include "lco_passes.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static bool
names_temp(struct lco_index index, uint32_t temp)
{
   return index.kind == LCO_INDEX_TEMP && index.value == temp;
}

/* The instruction that defines @temp for a read at @before, i.e. the last
 * definition in front of it.  A temporary is not single-assignment everywhere:
 * the Vulkan path re-uses temporary numbers inside a block, and taking the first
 * definition would hand back a value that is dead at the read. */
static struct lco_instr *
definition_before(struct lco_block *block, uint32_t temp, size_t before)
{
   struct lco_instr *found = NULL;
   for (size_t i = 0; i < before && i < block->instruction_count; ++i) {
      struct lco_instr *instr = block->instructions[i];
      if (!instr)
         continue;
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (names_temp(instr->defs[d], temp))
            found = instr;
   }
   return found;
}

static size_t
index_of(struct lco_block *block, const struct lco_instr *target)
{
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (block->instructions[i] == target)
         return i;
   return block->instruction_count;
}

/* Readers of @temp across the whole program.  A block-local scan is not enough:
 * a value can be defined in one block and read in another, and deleting a
 * producer on that evidence leaves a read with no definition. */
static unsigned
use_count(struct lco_program *program, uint32_t temp,
          const struct lco_instr *self)
{
   unsigned uses = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr || instr == self)
            continue;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (names_temp(instr->srcs[s], temp))
               uses++;
      }
   }
   return uses;
}

/* Both halves of the chain are the two-destination vop2 add: the value in defs
 * 0 and the lane-mask carry in defs 1. */
static bool
is_carry_alu(enum lco_opcode opcode)
{
   return opcode == LCO_OPCODE_V_ADD_U32 || opcode == LCO_OPCODE_V_ADD_I32;
}

/* Whether @index reads the constant @value, through an inline constant or a
 * materialisation.  The selector emits the materialisation form.  A shared
 * materialisation is fine: the fold removes it only when nothing else reads it
 * afterwards. */
static bool
reads_constant(struct lco_block *block, struct lco_index index, uint32_t value,
               size_t before, struct lco_instr **materialised)
{
   if (index.kind == LCO_INDEX_CONSTANT)
      return index.value == value && !index.modifiers;
   if (index.kind != LCO_INDEX_TEMP)
      return false;
   struct lco_instr *def = definition_before(block, index.value, before);
   if (!def || def->num_defs != 1 || def->num_srcs != 1)
      return false;
   if (def->opcode != LCO_OPCODE_V_MOV_IMM_B32 &&
       def->opcode != LCO_OPCODE_V_MOV_B32)
      return false;
   if (def->srcs[0].kind != LCO_INDEX_CONSTANT ||
       def->srcs[0].value != value || def->srcs[0].modifiers)
      return false;
   *materialised = def;
   return true;
}

static void
remove_instr(struct lco_block *block, const struct lco_instr *target)
{
   for (size_t i = 0; i < block->instruction_count; ++i) {
      if (block->instructions[i] == target) {
         lco_block_remove_instr_at(block, i);
         return;
      }
   }
}

/* Diagnostic (LCO_ADDC_GATE_DEBUG=1): every carry-ALU candidate with the
 * opcode that defines each source, so the shapes the front ends emit can be
 * read. */
static void
debug_dump(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (!instr || !is_carry_alu(instr->opcode))
            continue;
         fprintf(stderr, "carry-gate-dbg: %s",
                 lco_opcode_infos[instr->opcode].name);
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            const char *def = "const";
            if (src.kind == LCO_INDEX_TEMP) {
               struct lco_instr *d = definition_before(block, src.value, i);
               def = d ? lco_opcode_infos[d->opcode].name : "undef";
            }
            fprintf(stderr, " s%u=%s", s, def);
         }
         fprintf(stderr, "\n");
      }
   }
}

/* Find and apply one fold.  Returns true when the program changed, so the caller
 * can rescan: a fold removes instructions and therefore invalidates the indices
 * a scan would still be holding. */
static bool
fold_once(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *hi = block->instructions[i];
         if (!hi || !is_carry_alu(hi->opcode) || hi->num_defs != 2 ||
             hi->num_srcs != 2)
            continue;

         /* Either operand may hold the 0/1 carry. */
         for (unsigned slot = 0; slot < 2; ++slot) {
            const struct lco_index carry = hi->srcs[slot];
            if (carry.kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *select = definition_before(block, carry.value, i);
            if (!select || select->opcode != LCO_OPCODE_V_SELECT_B32 ||
                select->num_srcs != 3)
               continue;
            const size_t select_at = index_of(block, select);

            /* The selector turns a lane mask into 0/1; its third source is that
             * mask, and the low half's carry-out is what wrote it. */
            const struct lco_index mask = select->srcs[2];
            if (mask.kind != LCO_INDEX_TEMP ||
                mask.reg_class != LCO_REG_LANE_MASK)
               continue;
            struct lco_instr *low = definition_before(block, mask.value, select_at);
            if (!low || !is_carry_alu(low->opcode) || low->num_defs != 2 ||
                !names_temp(low->defs[1], mask.value))
               continue;
            const size_t low_at = index_of(block, low);

            struct lco_instr *one = NULL, *zero = NULL;
            if (!reads_constant(block, select->srcs[0], 1, select_at, &one) ||
                !reads_constant(block, select->srcs[1], 0, select_at, &zero))
               continue;

            /* The other operand is the high half's own sum, which the fold
             * absorbs.  It is usually its own instruction, but the two halves
             * can also be the same sum: swapping the halves of a 64-bit value
             * makes the high word lo + lo, and then the low half's add is the
             * operand and has to stay alive for the low word. */
            const struct lco_index part = hi->srcs[1 - slot];
            if (part.kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *part_def = definition_before(block, part.value, i);
            if (!part_def || !is_carry_alu(part_def->opcode) ||
                part_def->num_defs != 2 || part_def->num_srcs != 2)
               continue;
            const size_t part_at = index_of(block, part_def);
            const bool shared_low = part_def == low;
            if (!shared_low && use_count(program, part.value, hi) != 0)
               continue;
            if (use_count(program, carry.value, hi) != 0)
               continue;
            /* Only the selector may still read the mask. */
            if (use_count(program, mask.value, NULL) != 1)
               continue;
            /* Everything the rewrite reads has to be defined in front of it. */
            if (!(low_at < select_at && select_at < i && part_at < i))
               continue;

            hi->opcode = LCO_OPCODE_V_ADDC_U32;
            hi->num_defs = 1;
            hi->num_srcs = 3;
            hi->defs[1] = (struct lco_index){0};
            hi->srcs[0] = part_def->srcs[0];
            hi->srcs[1] = part_def->srcs[1];
            hi->srcs[2] = mask;
            for (unsigned s = 0; s < hi->num_srcs; ++s)
               hi->srcs[s].value_id = 0;

            if (!shared_low)
               remove_instr(block, part_def);
            remove_instr(block, select);
            /* The 0/1 materialisations go only if the fold left them unread. */
            if (one && use_count(program, one->defs[0].value, NULL) == 0)
               remove_instr(block, one);
            if (zero && use_count(program, zero->defs[0].value, NULL) == 0)
               remove_instr(block, zero);
            return true;
         }
      }
   }
   return false;
}


/* Whether a fold may take every reader of @temp away: @consumer is the only
 * instruction allowed to read it. */
static bool
sole_reader(struct lco_program *program, uint32_t temp,
            const struct lco_instr *consumer)
{
   return use_count(program, temp, consumer) == 0;
}

/* True when @block defines @lo and @hi as the two halves of one
 * p_parallelcopy2, i.e. they were unpacked from a single 64-bit value. */
static bool
same_pair(struct lco_block *block, uint32_t lo, uint32_t hi)
{
   if (lo == hi)
      return false;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      if (!instr || instr->opcode != LCO_OPCODE_P_PARALLELCOPY2 ||
          instr->num_defs < 2)
         continue;
      const uint32_t d0 = instr->defs[0].value;
      const uint32_t d1 = instr->defs[1].value;
      if ((d0 == lo && d1 == hi) || (d0 == hi && d1 == lo))
         return true;
   }
   /* The other way a 64-bit value is built: the high half comes from a 64-bit
    * shift of the low one and the low half is that shift's low word OR'd with
    * the value proper (the "x = hi:lo" idiom SPIR-V emits for a packed pair). */
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *shift = block->instructions[i];
      if (!shift || shift->opcode != LCO_OPCODE_V_SLL_B64 || shift->num_defs < 2)
         continue;
      if (shift->defs[1].value != hi)
         continue;
      const uint32_t shifted = shift->defs[0].value;
      for (size_t k = 0; k < block->instruction_count; ++k) {
         const struct lco_instr *or_instr = block->instructions[k];
         if (!or_instr || or_instr->opcode != LCO_OPCODE_V_OR_B32 ||
             or_instr->num_defs < 1 || or_instr->defs[0].value != lo)
            continue;
         if (names_temp(or_instr->srcs[0], shifted) ||
             names_temp(or_instr->srcs[1], shifted))
            return true;
      }
   }
   return false;
}

/* Fold one "a + (-b)" back into a 64-bit subtract.
 *
 * nir_opt_algebraic rewrites every subtract as "add a negated operand" (the
 * (isub a b) -> (iadd a (ineg b)) rule), so what reaches the selector is a
 * negation whose borrow had to become a value:
 *
 *    %lo:v, %mask:p = v_sub_u32   a_lo, b_lo
 *    %cmp:p         = v_cmp_lt_u32 a_lo, b_lo     ; the same borrow, recomputed
 *    %m1:v          = v_select_b32 -1, 0, %cmp
 *    %c2:p          = v_cmp_lg_i32 %m1, 0
 *    %v01:v         = v_select_b32 1, 0, %c2
 *    %neg:v         = v_ineg_i32   %v01
 *    %part:v, %m:p  = v_sub_i32    a_hi, b_hi
 *    %hi:v,   %m:p  = v_add_i32    %part, %neg
 *
 * v_subb_u32 subtracts one more when its gate's low 30 bits are all ones, and
 * the low subtract already put exactly that in %mask, so the whole borrow
 * materialisation collapses:
 *
 *    %lo:v, %mask:p = v_sub_u32   a_lo, b_lo
 *    %hi:v          = v_subb_u32  a_hi, b_hi, %mask
 *
 * The match is deliberately narrow: every value in the chain must have this one
 * reader, and both halves have to come from the same 64-bit value, or it is not
 * one 64-bit subtract.  Returns true when the program changed. */
static bool
fold_subtract_once(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *hi_add = block->instructions[i];
         if (!hi_add || hi_add->opcode != LCO_OPCODE_V_ADD_I32 ||
             hi_add->num_defs != 2 || hi_add->num_srcs != 2)
            continue;
         for (unsigned slot = 0; slot < 2; ++slot) {
            const struct lco_index neg = hi_add->srcs[slot];
            if (neg.kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *ineg = definition_before(block, neg.value, i);
            if (!ineg || ineg->opcode != LCO_OPCODE_V_INEG_I32 ||
                ineg->num_srcs != 1 || ineg->srcs[0].kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *v01 =
               definition_before(block, ineg->srcs[0].value, i);
            if (!v01 || v01->opcode != LCO_OPCODE_V_SELECT_B32 ||
                v01->num_srcs != 3 || v01->srcs[2].kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *c2 =
               definition_before(block, v01->srcs[2].value, i);
            if (!c2 || c2->opcode != LCO_OPCODE_V_CMP_LG_I32 ||
                c2->num_srcs != 2 || c2->srcs[0].kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *m1 =
               definition_before(block, c2->srcs[0].value, i);
            if (!m1 || m1->opcode != LCO_OPCODE_V_SELECT_B32 ||
                m1->num_srcs != 3 || m1->srcs[2].kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *cmp =
               definition_before(block, m1->srcs[2].value, i);
            if (!cmp || cmp->opcode != LCO_OPCODE_V_CMP_LT_U32 ||
                cmp->num_srcs != 2 || cmp->srcs[0].kind != LCO_INDEX_TEMP ||
                cmp->srcs[1].kind != LCO_INDEX_TEMP)
               continue;
            /* The high half's own subtract, read only here. */
            const struct lco_index part = hi_add->srcs[1 - slot];
            if (part.kind != LCO_INDEX_TEMP)
               continue;
            struct lco_instr *part_def = definition_before(block, part.value, i);
            if (!part_def ||
                (part_def->opcode != LCO_OPCODE_V_SUB_I32 &&
                 part_def->opcode != LCO_OPCODE_V_SUB_U32) ||
                part_def->num_defs != 2 || part_def->num_srcs != 2)
               continue;
            if (part_def->srcs[0].kind != LCO_INDEX_TEMP ||
                part_def->srcs[1].kind != LCO_INDEX_TEMP)
               continue;
            /* Every temporary in the chain must have exactly this one reader. */
            if (!sole_reader(program, neg.value, hi_add) ||
                !sole_reader(program, part.value, hi_add) ||
                !sole_reader(program, ineg->srcs[0].value, ineg) ||
                !sole_reader(program, v01->srcs[2].value, v01) ||
                !sole_reader(program, c2->srcs[0].value, c2) ||
                !sole_reader(program, m1->srcs[2].value, m1))
               continue;
            const uint32_t a_lo = cmp->srcs[0].value;
            const uint32_t b_lo = cmp->srcs[1].value;
            const uint32_t a_hi = part_def->srcs[0].value;
            const uint32_t b_hi = part_def->srcs[1].value;
            /* The low subtract that already produced this borrow mask. */
            struct lco_instr *low = NULL;
            size_t low_at = 0;
            for (size_t k = 0; k < i; ++k) {
               struct lco_instr *cand = block->instructions[k];
               if (cand && cand->opcode == LCO_OPCODE_V_SUB_U32 &&
                   cand->num_defs == 2 && names_temp(cand->srcs[0], a_lo) &&
                   names_temp(cand->srcs[1], b_lo)) {
                  low = cand;
                  low_at = k;
               }
            }
            if (!low || !(low_at < i))
               continue;
            /* Both operands must be the high halves of the same 64-bit values. */
            if (!same_pair(block, a_lo, a_hi) || !same_pair(block, b_lo, b_hi))
               continue;

            hi_add->opcode = LCO_OPCODE_V_SUBB_U32;
            hi_add->num_defs = 1;
            hi_add->num_srcs = 3;
            hi_add->defs[1] = (struct lco_index){0};
            hi_add->srcs[0] = part_def->srcs[0];
            hi_add->srcs[1] = part_def->srcs[1];
            hi_add->srcs[2] = low->defs[1];
            for (unsigned s = 0; s < hi_add->num_srcs; ++s)
               hi_add->srcs[s].value_id = 0;

            remove_instr(block, part_def);
            remove_instr(block, ineg);
            remove_instr(block, v01);
            remove_instr(block, c2);
            remove_instr(block, m1);
            /* Nothing else read the borrow compare: the mask came straight off
             * the low subtract's second destination. */
            if (use_count(program, cmp->defs[0].value, NULL) == 0)
               remove_instr(block, cmp);
            return true;
         }
      }
   }
   return false;
}


/* Fold the other shape the same arithmetic arrives in: nir_lower_int64's own
 * lowering of a 64-bit subtract, after the algebraic pass has already turned the
 * outer subtract into "high half + (-borrow)".
 *
 *    %lo:v, %mask:p = v_sub_u32   a_lo, b_lo
 *    %cmp:p         = v_cmp_lt_u32 a_lo, b_lo
 *    %b01:v         = v_select_b32 1, 0, %cmp
 *    %part:v, %m:p  = v_sub_i32   a_hi, b_hi
 *    %hi:v,   %m:p  = v_sub_i32   %part, %b01
 *
 * becomes the same two instructions as the negated-operand form.  Both shapes
 * exist because a subtract can reach the selector either as "sub a (sub hi,
 * borrow)" or, through the algebraic rewrite, as "add hi (-borrow)". */
static bool
fold_subtract_value_once(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *hi = block->instructions[i];
         if (!hi || (hi->opcode != LCO_OPCODE_V_SUB_I32 &&
                     hi->opcode != LCO_OPCODE_V_SUB_U32) ||
             hi->num_defs != 2 || hi->num_srcs != 2)
            continue;
         const struct lco_index b01 = hi->srcs[1];
         const struct lco_index part = hi->srcs[0];
         if (b01.kind != LCO_INDEX_TEMP || part.kind != LCO_INDEX_TEMP)
            continue;
         struct lco_instr *select = definition_before(block, b01.value, i);
         if (!select || select->opcode != LCO_OPCODE_V_SELECT_B32 ||
             select->num_srcs != 3 || select->srcs[2].kind != LCO_INDEX_TEMP)
            continue;
         struct lco_instr *one = NULL, *zero = NULL;
         if (!reads_constant(block, select->srcs[0], 1, i, &one) ||
             !reads_constant(block, select->srcs[1], 0, i, &zero))
            continue;
         struct lco_instr *cmp = definition_before(block, select->srcs[2].value, i);
         if (!cmp || cmp->opcode != LCO_OPCODE_V_CMP_LT_U32 ||
             cmp->num_srcs != 2 || cmp->srcs[0].kind != LCO_INDEX_TEMP ||
             cmp->srcs[1].kind != LCO_INDEX_TEMP)
            continue;
         struct lco_instr *part_def = definition_before(block, part.value, i);
         if (!part_def ||
             (part_def->opcode != LCO_OPCODE_V_SUB_I32 &&
              part_def->opcode != LCO_OPCODE_V_SUB_U32) ||
             part_def->num_defs != 2 || part_def->num_srcs != 2 ||
             part_def->srcs[0].kind != LCO_INDEX_TEMP ||
             part_def->srcs[1].kind != LCO_INDEX_TEMP)
            continue;
         if (!sole_reader(program, b01.value, hi) ||
             !sole_reader(program, part.value, hi))
            continue;
         const uint32_t a_lo = cmp->srcs[0].value;
         const uint32_t b_lo = cmp->srcs[1].value;
         const uint32_t a_hi = part_def->srcs[0].value;
         const uint32_t b_hi = part_def->srcs[1].value;
         struct lco_instr *low = NULL;
         size_t low_at = 0;
         for (size_t k = 0; k < i; ++k) {
            struct lco_instr *cand = block->instructions[k];
            if (cand && cand->opcode == LCO_OPCODE_V_SUB_U32 &&
                cand->num_defs == 2 && names_temp(cand->srcs[0], a_lo) &&
                names_temp(cand->srcs[1], b_lo)) {
               low = cand;
               low_at = k;
            }
         }
         if (!low || !(low_at < i))
            continue;
         if (!same_pair(block, a_lo, a_hi) || !same_pair(block, b_lo, b_hi))
            continue;

         hi->opcode = LCO_OPCODE_V_SUBB_U32;
         hi->num_defs = 1;
         hi->num_srcs = 3;
         hi->defs[1] = (struct lco_index){0};
         hi->srcs[0] = part_def->srcs[0];
         hi->srcs[1] = part_def->srcs[1];
         hi->srcs[2] = low->defs[1];
         for (unsigned s = 0; s < hi->num_srcs; ++s)
            hi->srcs[s].value_id = 0;

         remove_instr(block, part_def);
         remove_instr(block, select);
         if (use_count(program, cmp->defs[0].value, NULL) == 0)
            remove_instr(block, cmp);
         (void)one;
         (void)zero;
         return true;
      }
   }
   return false;
}

bool
lco_lower_carry_gate(struct lco_program *program)
{
   if (!program || lco_flag_enabled(LCO_FLAG_NO_ADDC_GATE))
      return false;

   if (lco_flag_enabled(LCO_FLAG_ADDC_GATE_DEBUG))
      debug_dump(program);

   bool changed = false;
   while (fold_once(program) || fold_subtract_once(program) ||
          fold_subtract_value_once(program))
      changed = true;
   if (lco_flag_enabled(LCO_FLAG_ADDC_GATE_DEBUG)) {
      fprintf(stderr, "carry-gate-dbg: folded=%d\n", (int)changed);
      if (changed)
         lco_print_program(program, stderr);
   }
   return changed;
}
