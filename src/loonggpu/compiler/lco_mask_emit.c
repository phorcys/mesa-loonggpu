/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_cfg.h"
#include "lco_ir.h"
#include "lco_mask.h"
#include "lco_mask_alloc.h"
#include "lco_opcodes.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The pass allocates instructions through lco_instr_create (see lco_ir.c) and
 * frees the ones it deletes, so its allocation calls have to be the accounted
 * wrappers like every other pass's: a plain free() would leave the allocation
 * recorded as outstanding. */
#include "lco_alloc_override.h"

/* Turn the selector's per-region mask installs into per-instruction PJ2
 * selectors.
 *
 * The selector enters a region by copying the region's mask into p0
 * ("p124 = s_mov_b32 <value>"), so every instruction in the region runs under
 * p0 = that value.  That works for one mask at a time: a nested region has to
 * park its parent, a merge has to restore it, and a break cannot narrow the
 * values it does not happen to have in hand.  The hardware does not need the
 * install: every instruction carries PJ2, which names the mask register it
 * reads, so a value can stay in a mask register and each block can name the
 * one it runs under.  lco_mask_analysis.c decides the values; this emitter
 * consumes the shape the selector emits:
 *
 *   - p0 starts out as the live mask (the hardware enters the wave with it);
 *   - a region entry is "p0 = s_mov_b32 V" where V is the region's mask,
 *     usually reached through the copy the selector writes once per region
 *     ("V0 = s_mov p0", "V1 = s_and p0, p0");
 *   - every other lane-mask value is an ordinary temporary.
 *
 * and produces:
 *
 *   - no install at all: the mask a block runs under changes at the same point
 *     in the instruction stream, but the value lives in its own lane-mask
 *     register instead of being copied into p0;
 *   - for a value whose definition can write a register, that definition writes
 *     it - "p1 = s_and_b32 p0, s0" instead of "V = s_and ...; p1 = s_mov V";
 *   - for the others, one "pN = s_mov_b32 V" where the value's register is
 *     filled: right after a definition it does not write, or right before each
 *     use when the value did not fit and was spilled;
 *   - instr->pj2 = the register's number minus LCO_PREDICATE_BASE for every
 *     gated instruction, so the hardware gates it by the value the install
 *     would have placed in p0.
 *
 * Which register a value gets, where it is filled and whether it is spilled is
 * lco_mask_alloc.c's answer, not this file's: the emitter adds the copies that
 * answer asks for and nothing else.
 *
 * What the emitter will not do: guess.  A predicate write it does not model, a
 * value it cannot define, or a fragment program in whole-quad mode are reported
 * as "the emission does not describe this program", and the program stays
 * untouched.  A shape the model describes but cannot afford - more masks live
 * than four registers hold - is not a refusal: it is spilled.
 */

struct mask_value {
   struct lco_index value;
   /* Which of the four lane-mask registers the value lives in, where the
    * register is filled, and whether the live range had to be split at block
    * boundaries.  lco_mask_alloc.c decides all of it; this file emits it.
    * pj2 is the register's number minus LCO_PREDICATE_BASE, so the allocation
    * owns the selector. */
   struct lco_mask_reg_assignment allocation;
   /* True when the value gates at least one instruction.  A value that only
    * feeds scalar instructions (a branch condition, a mask arithmetic input)
    * never has to sit in a register and needs neither a fill nor a register. */
   bool needed;
};

struct flat_pos {
   struct lco_block *block;
   struct lco_instr *instr;
   /* Position inside the block, for diagnostics. */
   size_t index;
};

struct instr_list {
   struct lco_instr **items;
   size_t count;
   size_t capacity;
};

struct emit_context {
   struct lco_program *program;
   struct flat_pos *flat;
   size_t flat_count;
   /* The mask governing each instruction, UNDEF for an install (the install
    * itself is deleted and gates nothing). */
   struct lco_index *governing;
   bool *is_install;
   /* An install that recomputes the live mask in place ("p0 = s_wqm_b32 V",
    * "p0 = s_andn2_b32 p0, %cond"): it is not a copy, so it stays in the
    * stream, and its own execution runs under the mask live before it. */
   bool *keeps;
   /* Set where a value-copy pseudo was rewritten into selects: the position no
    * longer has an instruction to put a selector on. */
   bool *replaced;
   struct mask_value *values;
   size_t value_count;
   /* Per temporary: the value it is a copy of, UNDEF when it is a
    * definition. */
   struct lco_index *alias;
   /* Definitions per temporary: a temporary with more than one is a variable
    * the selector updates in place and is not aliased. */
   uint16_t *def_counts;
   /* The program keeps more masks live in one block than the file has
    * registers, so every gated instruction copies its own value first, into
    * per_use_register (lco_mask_alloc.c's last resort). */
   bool fallback;
   uint8_t per_use_register;
   /* Copies the emission wrote, for the statistics. */
   unsigned fill_count;
   char *error;
   size_t error_size;
};

static bool
emit_fail(struct emit_context *ctx, const char *format, ...)
{
   if (ctx->error && ctx->error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(ctx->error, ctx->error_size, format, args);
      va_end(args);
   }
   return false;
}

static bool
same_value(const struct lco_index *a, const struct lco_index *b)
{
   return a->kind == b->kind && a->reg_class == b->reg_class &&
          a->value == b->value;
}

static bool
is_predicate(const struct lco_index *index)
{
   return index->kind == LCO_INDEX_FIXED &&
          index->reg_class == LCO_REG_LANE_MASK &&
          index->value >= LCO_PREDICATE_BASE &&
          index->value < LCO_PREDICATE_END;
}

static struct lco_index
predicate_value(unsigned slot)
{
   return lco_fixed(LCO_REG_LANE_MASK, LCO_PREDICATE_BASE + slot);
}

/* Follow the copy chain the selector writes around a mask.  The chain is a
 * property of how the selector spells a value, not of the model, so it is
 * resolved away instead of being modelled. */
static struct lco_index
resolve_alias(const struct emit_context *ctx, struct lco_index index)
{
   unsigned steps = 0;
   while (index.kind == LCO_INDEX_TEMP &&
          index.value < ctx->program->next_temp &&
          ctx->alias[index.value].kind != LCO_INDEX_UNDEF && steps++ < 64)
      index = ctx->alias[index.value];
   return index;
}

/* A definition that only restates its source: the selector's parent copies
 * ("s_mov pdst, psrc" and "s_and pdst, psrc, psrc"). */
static bool
restates_source(const struct lco_instr *instr)
{
   if (instr->num_srcs == 1 &&
       (lco_opcode_infos[instr->opcode].is_value_copy ||
        instr->opcode == LCO_OPCODE_S_MOV_B32))
      return true;
   if (instr->opcode == LCO_OPCODE_S_AND_B32 && instr->num_srcs == 2)
      return same_value(&instr->srcs[0], &instr->srcs[1]);
   return false;
}

/* Per-lane instructions: the hardware reads their lane mask from PJ2, so the
 * emission has to name the region's value on every one of them.  Shared-memory
 * accesses belong here even though they are not VOP forms: a gated
 * `store_sm_b32` writes only the selected lanes and a gated `load_sm_b32`
 * updates only the selected destinations, and a gated load suppresses rather
 * than clears.  They carry the selector in the same HI[17:16] window as the
 * vop-imm forms (the atomic_sm_swap_b32 row places PJ2 at INST_HI[17:16]).
 *
 * Leaving them out runs every LDS access wave-wide under whatever the mask
 * register happens to hold. */
static bool
is_vector_format(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_SM_MEM:
   case LCO_FORMAT_SM_ATOMIC:
   case LCO_FORMAT_SM_ATOMIC_CMPSWAP:
   case LCO_FORMAT_SM_PERM:
   case LCO_FORMAT_LOAD_SM_INTERP:
   case LCO_FORMAT_VOP0:
   case LCO_FORMAT_VOP1:
   case LCO_FORMAT_VOP1_SGPR_DST:
   case LCO_FORMAT_VOP2:
   case LCO_FORMAT_VOP2_CARRY:
   case LCO_FORMAT_VOP2_CARRY_IN:
   case LCO_FORMAT_VOP2_COMPARE:
   case LCO_FORMAT_VOP3:
   case LCO_FORMAT_VOP3_SELECT:
   case LCO_FORMAT_VOP_IMM_B32:
   case LCO_FORMAT_VOP_IMM_BINARY:
   case LCO_FORMAT_VOP_IMM_COMPARE:
   case LCO_FORMAT_VOP2_TWO_ADDRESS:
   case LCO_FORMAT_VOP_IMM_TWO_ADDRESS:
   case LCO_FORMAT_VOP1_WIDE_DST:
   case LCO_FORMAT_VOP1_WIDE_SRC:
   case LCO_FORMAT_VOP1_WIDE:
   case LCO_FORMAT_VOP2_WIDE:
   case LCO_FORMAT_VOP2_WIDE_COMPARE:
   case LCO_FORMAT_VOP2_WIDE_MIXED:
   case LCO_FORMAT_VOP3_WIDE:
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
   case LCO_FORMAT_ATOMIC_V_BUFF:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_BUFF_WIDE:
   case LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE:
   case LCO_FORMAT_LOAD_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_FLAT:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP:
   case LCO_FORMAT_ATOMIC_V_FLAT_WIDE:
   case LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE:
   case LCO_FORMAT_STORE_V_FLAT:
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
   case LCO_FORMAT_V_INTERP_1_F32:
   case LCO_FORMAT_V_INTERP_2_F32:
   case LCO_FORMAT_V_INTERP_MOV_B32:
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
   case LCO_FORMAT_LOAD_V_TEX_MIP:
   case LCO_FORMAT_V_EMIT2:
   case LCO_FORMAT_V_EMIT3:
      return true;
   default:
      return false;
   }
}

static bool
opcode_has_pj2(enum lco_opcode opcode)
{
   struct lg200_instruction probe = {0};
   return lg200_insert_field(lco_opcode_infos[opcode].machine_opcode,
                             LG200_FIELD_PJ2, 0, &probe);
}

/* True when the instruction is per-lane at run time, i.e. when the hardware has
 * to gate it.  Vector instructions are; so are the value-copy pseudos whose
 * destinations are VGPRs, because lco_ssa_elimination lowers them to v_mov
 * after allocation and the move inherits the selector recorded here.  A copy of
 * scalar data or a mask is wave-wide and stays ungated. */
static bool
instruction_is_gated(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (is_vector_format(info->format))
      return true;
   if (!info->is_value_copy || instr->num_defs == 0)
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class != LCO_REG_VGPR)
         return false;
   return true;
}

/* The parallel copy that materializes a group of "width" temporaries. */
static enum lco_opcode
group_copy_opcode(unsigned width)
{
   switch (width) {
   case 2:
      return LCO_OPCODE_P_PARALLELCOPY2;
   case 3:
      return LCO_OPCODE_P_PARALLELCOPY3;
   case 4:
      return LCO_OPCODE_P_PARALLELCOPY4;
   case 5:
      return LCO_OPCODE_P_PARALLELCOPY5;
   default:
      return LCO_OPCODE_COUNT;
   }
}

/* True when the instruction reads a register group that contains a value with
 * several definitions.  Such a value is a variable the allocator places on its
 * own, so the group is neither consecutive nor aligned; the instruction needs
 * the copy make_group_copy() builds.  The group is also needed when a member is
 * a merge destination: it gains the entry move the merge pre-pass emits, so it
 * is a variable even when the stream defined it once. */
static bool
group_copy_needed(const struct emit_context *ctx, const struct lco_instr *instr,
                  unsigned width, const struct lco_index *merge_inits,
                  size_t merge_count)
{
   if (width < 2 || instr->num_srcs < width)
      return false;
   for (unsigned s = 0; s < width; ++s) {
      const struct lco_index src = instr->srcs[s];
      if (src.kind != LCO_INDEX_TEMP || src.value >= ctx->program->next_temp)
         return false;
      if (ctx->def_counts[src.value] > 1)
         return true;
      for (size_t k = 0; k < merge_count; ++k)
         if (same_value(&merge_inits[k], &src))
            return true;
   }
   return false;
}

/* "p_parallelcopyN %q0..%qN = %s0..%sN" in front of the instruction, and the
 * instruction reads the group.  The destinations are fresh, single-definition
 * temporaries, which is what the register group the encoding needs is made
 * of. */
static struct lco_instr *
make_group_copy(struct emit_context *ctx, struct lco_instr *instr,
                unsigned width)
{
   const enum lco_opcode opcode = group_copy_opcode(width);
   if (opcode == LCO_OPCODE_COUNT)
      return NULL;
   struct lco_instr *copy = lco_instr_create(opcode);
   if (!copy)
      return NULL;
   copy->num_defs = width;
   copy->num_srcs = width;
   for (unsigned i = 0; i < width; ++i) {
      const struct lco_index group = lco_temp(ctx->program, LCO_REG_VGPR);
      copy->defs[i] = group;
      copy->srcs[i] = instr->srcs[i];
      instr->srcs[i] = group;
   }
   return copy;
}

/* An instruction the hardware cannot gate with PJ2 but which writes per-lane
 * state.  The SIO ring forms write one slot per active lane and carry no
 * selector of their own, so they run under the live mask register: the value
 * the region runs under has to be installed into p0 before them. */
static bool
instruction_needs_p0_mask(const struct lco_instr *instr)
{
   switch (instr->opcode) {
   case LCO_OPCODE_SIOWRROT:
   case LCO_OPCODE_SIOWRROT_IMM:
   case LCO_OPCODE_SIOWRROT_IMM_C4:
   case LCO_OPCODE_SIORDROT_ID_C4:
   case LCO_OPCODE_SIOEXPORT:
      return true;
   default:
      return false;
   }
}

/* Decide the value every instruction runs under and which installs survive.
 * The walk starts at the live mask (p0 on entry) and follows the selector's
 * installs.  A value in physical[] is one a lane-writing instruction without a
 * selector runs under: its install stays in the stream, and everything after it
 * runs under p0. */
static bool
scan_governing(struct emit_context *ctx, const struct lco_index *physical,
               size_t physical_count, bool keep_p0_restore,
               struct lco_mask_emit_stats *stats)
{
   memset(ctx->is_install, 0, ctx->flat_count * sizeof(*ctx->is_install));
   memset(ctx->keeps, 0, ctx->flat_count * sizeof(*ctx->keeps));
   memset(ctx->governing, 0, ctx->flat_count * sizeof(*ctx->governing));
   struct lco_index current = predicate_value(0);
   /* Whether a kept install has already rewritten the execution mask in
    * hardware.  A "restore the entry mask" copy is only redundant while every
    * install was replaced by a per-instruction selector; a *computed* install
    * (the xfb store guard's "p0 = s_and_b32 p0, %lanes", whole-quad's
    * "p0 = s_wqm_b32", discard's "p0 = s_andn2_b32") stays in the stream and
    * physically narrows p0, so a later restore puts the wave's full mask back
    * and dropping it silently truncates every lane outside the narrowed set. */
   bool live_mask_rewritten = false;
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      struct lco_instr *instr = ctx->flat[p].instr;
      bool install = false;
      bool computed = false;
      /* Which of the four registers the install writes.  Any of them: all four
       * are equally usable, and which one the selector picks is its own
       * choice.  The in-place form ("p0 = s_andn2_b32 p0, %cond") is therefore
       * one spelling among several, not a requirement - a selector that writes
       * p2 makes everything after it run under p2. */
      unsigned installed = LCO_PREDICATE_BASE;
      unsigned installed_count = 0;
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         const struct lco_index def = instr->defs[d];
         if (!is_predicate(&def))
            continue;
         installed = def.value;
         ++installed_count;
         if (instr->opcode == LCO_OPCODE_S_MOV_B32 && instr->num_srcs == 1)
            install = true;
         else
            computed = true;
      }
      if (installed_count > 1) {
         /* One instruction writes one mask register.  Two would name two
          * governing values for the instructions after it, and nothing the
          * selector emits looks like that. */
         emit_fail(ctx, "%s writes %u mask registers",
                   lco_opcode_infos[instr->opcode].name, installed_count);
         return false;
      }
      if (install && computed) {
         emit_fail(ctx, "%s both copies and recomputes the live mask",
                   lco_opcode_infos[instr->opcode].name);
         return false;
      }
      if (install) {
         const struct lco_index source = resolve_alias(ctx, instr->srcs[0]);
         bool stays = false;
         if (source.kind == LCO_INDEX_FIXED &&
             source.reg_class != LCO_REG_LANE_MASK)
            stays = true;
         /* Restoring the entry mask ("p0 = s_mov_b32 <the capture>") resolves
          * through the capture's alias to p0 itself.  The model calls it p0
          * because the entry capture is the live mask by definition, but once
          * a region install has physically written p0 the register no longer
          * holds it, so the write has to stay - but only in a program that
          * keeps physical installs at all.  With every install replaced by a
          * selector, p0 is never rewritten and the restore is redundant. */
         if ((keep_p0_restore || live_mask_rewritten) &&
             is_predicate(&source) &&
             source.value == LCO_PREDICATE_BASE)
            stays = true;
         for (size_t k = 0; k < physical_count && !stays; ++k)
            if (same_value(&physical[k], &source))
               stays = true;
         if (stays) {
            ctx->is_install[p] = true;
            ctx->keeps[p] = true;
            ctx->governing[p] = current;
            current = predicate_value(installed - LCO_PREDICATE_BASE);
            /* Only a write to p0 can have disturbed the launch mask. */
            live_mask_rewritten |= installed == LCO_PREDICATE_BASE;
            if (stats)
               ++stats->physical_installs;
            continue;
         }
         ctx->is_install[p] = true;
         current = source;
         if (stats)
            ++stats->installs;
         continue;
      }
      if (computed) {
         /* Whole-quad mode opens with "p0 = s_wqm_b32 %exact" and discard
          * narrows with "p0 = s_andn2_b32 p0, %cond": the live mask is
          * recomputed in place rather than filled from a value.  The
          * instruction is the definition, it stays in the stream, and the
          * value that governs everything after it *is* p0.  Its own execution
          * uses the mask that was live before it, which is why the position
          * keeps the previous governing value. */
         ctx->is_install[p] = true;
         ctx->keeps[p] = true;
         ctx->governing[p] = current;
         current = predicate_value(installed - LCO_PREDICATE_BASE);
         /* Only a write to p0 can have disturbed the launch mask. */
         live_mask_rewritten |= installed == LCO_PREDICATE_BASE;
         if (stats)
            ++stats->computed_installs;
         continue;
      }
      ctx->governing[p] = current;
   }
   return true;
}

static bool
list_push(struct instr_list *list, struct lco_instr *instr)
{
   if (list->count == list->capacity) {
      const size_t capacity = list->capacity ? list->capacity * 2 : 16;
      struct lco_instr **items = realloc(list->items, capacity * sizeof(*items));
      if (!items)
         return false;
      list->items = items;
      list->capacity = capacity;
   }
   list->items[list->count++] = instr;
   return true;
}

static void
list_finish(struct instr_list *list)
{
   free(list->items);
   list->items = NULL;
   list->count = 0;
   list->capacity = 0;
}

/* "pN = s_mov_b32 V": put V where the hardware can select it. */
static struct lco_instr *
make_slot_copy(struct lco_index value, unsigned reg)
{
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_S_MOV_B32);
   if (!copy)
      return NULL;
   copy->num_defs = 1;
   copy->defs[0] = predicate_value(reg);
   copy->num_srcs = 1;
   copy->srcs[0] = value;
   return copy;
}

/* "def = mask ? src : def".  A mask-gated vector write CLEARS the lanes outside
 * the mask on this hardware - a gated v_mov zeroes them, it does not preserve
 * them - so a value merged from several predicated exits cannot be built from
 * masked copies: the last copy wipes the lanes the earlier ones wrote.  The
 * select reads the mask as a per-lane source and writes every lane, which is
 * the merge such a value needs. */
static struct lco_instr *
make_select(const struct lco_index *def, const struct lco_index *src,
            const struct lco_index *old, const struct lco_index *mask)
{
   struct lco_instr *select = lco_instr_create(LCO_OPCODE_V_SELECT_B32);
   if (!select)
      return NULL;
   select->num_defs = 1;
   select->defs[0] = *def;
   select->num_srcs = 3;
   select->srcs[0] = *src;
   select->srcs[1] = *old;
   select->srcs[2] = *mask;
   return select;
}

/* "def = src": the read of the merge value goes through its own instruction so
 * the select below never reads and writes one temporary (the SSA passes assume
 * a definition does not also use its own result). */
static struct lco_instr *
make_move(const struct lco_index *def, const struct lco_index *src)
{
   struct lco_instr *move = lco_instr_create(LCO_OPCODE_V_MOV_B32);
   if (!move)
      return NULL;
   move->num_defs = 1;
   move->defs[0] = *def;
   move->num_srcs = 1;
   move->srcs[0] = *src;
   return move;
}

/* Remove a definition whose value no longer has a use.  The copies the
 * selector writes per region ("V0 = s_mov p0") become dead once the installs
 * they fed are gone; leaving them would keep dead scalar traffic in every
 * shader the model covers. */
static unsigned
drop_dead_copies(struct lco_program *program)
{
   unsigned removed = 0;
   bool changed = true;
   for (unsigned round = 0; changed && round < 8; ++round) {
      changed = false;
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            if (!restates_source(instr) || instr->num_defs != 1 ||
                instr->is_entry_capture)
               continue;
            const struct lco_index def = instr->defs[0];
            if (def.kind != LCO_INDEX_TEMP)
               continue;
            bool used = false;
            for (size_t b2 = 0; b2 < program->block_count && !used; ++b2) {
               const struct lco_block *other = program->blocks[b2];
               for (size_t i2 = 0; i2 < other->instruction_count && !used; ++i2) {
                  const struct lco_instr *scan = other->instructions[i2];
                  for (unsigned s = 0; s < scan->num_srcs; ++s)
                     if (same_value(&scan->srcs[s], &def)) {
                        used = true;
                        break;
                     }
               }
            }
            if (used)
               continue;
            lco_block_remove_instr_at(block, i);
            free(instr);
            --i;
            ++removed;
            changed = true;
         }
      }
   }
   return removed;
}

/* Does the destination of a region copy have to be merged back?
 *
 * A mask-gated vector write clears the lanes outside the mask, so a value whose
 * other lanes are read *after* the region has to be rebuilt lane by lane: the
 * merge reads the copy's result and the previous value and selects, which also
 * needs a definition of the destination on every path (the entry move).  A
 * value the region itself consumes needs neither: every read of it runs under
 * the same mask, after the copy, on a path the copy dominates, so the cleared
 * lanes are exactly the lanes that never read it.
 *
 * Merging those as well is not just redundant, it is expensive: each one costs
 * a select, a copy of the old value and an entry move, and the entry move stays
 * live across the whole entry block.
 *
 * The answer is "merge" whenever that proof cannot be made: more than one
 * definition, a read under another mask, a read the definition does not
 * dominate (a loop back edge), or no control-flow graph to prove it with. */
static bool
copy_value_needs_merge(const struct emit_context *ctx, const struct lco_cfg *cfg,
                       const uint32_t *def_counts, const struct lco_index *value,
                       const struct lco_index *mask, size_t def_block,
                       size_t def_position)
{
   if (!cfg || value->value >= ctx->program->next_temp ||
       def_counts[value->value] != 1)
      return true;
   /* The mask has to be a single definition as well: a loop-carried mask value
    * is updated in place, so "the same mask value" at the read is not the lane
    * set the copy ran under. */
   if (mask->kind == LCO_INDEX_TEMP && mask->value < ctx->program->next_temp &&
       def_counts[mask->value] != 1)
      return true;
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      const struct lco_instr *instr = ctx->flat[p].instr;
      bool reads = false;
      for (unsigned s = 0; s < instr->num_srcs && !reads; ++s)
         reads = same_value(&instr->srcs[s], value);
      if (!reads)
         continue;
      /* A lane outside the region executes this read only when the mask is not
       * the region's own: that is what "read after the region" means. */
      if (!same_value(&ctx->governing[p], mask))
         return true;
      const size_t block = ctx->flat[p].block->index;
      if (block == def_block && p < def_position)
         return true;
      if (!lco_cfg_dominates(cfg, def_block, block))
         return true;
   }
   return false;
}

/* Definitions per temporary: "one" is what copy_value_needs_merge needs to see
 * before it may leave a copy unmerged (a second definition could be reached by
 * a path the first one does not dominate). */
static void
count_temp_definitions(const struct lco_program *program, uint32_t temp_count,
                       uint32_t *def_counts)
{
   memset(def_counts, 0, temp_count * sizeof(*def_counts));
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temp_count)
               ++def_counts[def.value];
         }
      }
   }
}

/* Can the instruction that produces this value write the lane-mask register the
 * allocation gives it, instead of a temporary the emission would then copy?
 *
 * Only a scalar instruction that produces nothing else qualifies, and only when
 * every use can read a register where it reads the temporary.  A lane-mask
 * register is an ordinary scalar operand, so the scalar forms and the lane-mask
 * operand of a vector instruction both take it; a copy pseudo, an aligned
 * source group and the ABI's entry capture are the shapes that name their
 * operands for reasons of their own, and they keep the temporary.
 *
 * The gain is the copy: the value is computed where it belongs, which is what
 * makes "a region mask costs one instruction" true instead of "one instruction
 * and one copy". */
static bool
definition_can_write_register(const struct emit_context *ctx,
                              const struct lco_index *value)
{
   const struct lco_instr *def = NULL;
   unsigned defs = 0;
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      const struct lco_instr *instr = ctx->flat[p].instr;
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (same_value(&instr->defs[d], value)) {
            def = instr;
            ++defs;
         }
   }
   if (defs != 1 || !def || def->num_defs != 1 || def->is_entry_capture ||
       def->is_phi_copy)
      return false;
   switch (def->opcode) {
   case LCO_OPCODE_S_MOV_B32:
   case LCO_OPCODE_S_AND_B32:
   case LCO_OPCODE_S_ANDN2_B32:
   case LCO_OPCODE_S_OR_B32:
   case LCO_OPCODE_S_XOR_B32:
      break;
   default:
      return false;
   }
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      const struct lco_instr *instr = ctx->flat[p].instr;
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         if (!same_value(&instr->srcs[s], value))
            continue;
         if (info->is_pseudo || info->src_group_size >= 2)
            return false;
      }
   }
   return true;
}

/* Rewrite the values the allocation computed straight into their register: the
 * producing instruction writes the register, and every read of the temporary
 * becomes a read of that register.  Nothing is copied, so the value owns the
 * register from its definition on - which is exactly the live range the
 * allocation used. */
static void
compute_values_in_registers(struct emit_context *ctx)
{
   for (size_t v = 0; v < ctx->value_count; ++v) {
      struct mask_value *value = &ctx->values[v];
      if (!value->allocation.writes_register)
         continue;
      if (value->allocation.phys >= LCO_MASK_REG_COUNT) {
         /* The allocation could not keep the promise; the fills it placed are
          * the answer. */
         value->allocation.writes_register = false;
         continue;
      }
      const struct lco_index target = predicate_value(value->allocation.phys);
      for (size_t p = 0; p < ctx->flat_count; ++p) {
         struct lco_instr *instr = ctx->flat[p].instr;
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (same_value(&instr->defs[d], &value->value))
               instr->defs[d] = target;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (same_value(&instr->srcs[s], &value->value))
               instr->srcs[s] = target;
      }
   }
}

/* Give every value a lane-mask register.  The allocation itself is
 * lco_mask_alloc.c; this builds the description it needs - the flattened
 * stream, which position belongs to which block, and which value gates each
 * position - and keeps the result next to the value.
 *
 * Only the instructions the hardware actually gates are uses: a scalar
 * instruction reads the value as an ordinary source (that is how a branch tests
 * it), so it neither needs nor holds a register. */
static bool
allocate_values(struct emit_context *ctx, struct lco_mask_emit_stats *stats,
                bool compute_in_registers)
{
   const size_t blocks = ctx->program->block_count;
   size_t *block_first = calloc(blocks + 1, sizeof(*block_first));
   uint32_t *flat_block = calloc(ctx->flat_count, sizeof(*flat_block));
   uint32_t *governing = calloc(ctx->flat_count, sizeof(*governing));
   struct lco_instr **flat_instr =
      calloc(ctx->flat_count, sizeof(*flat_instr));
   struct lco_index *values = calloc(ctx->value_count, sizeof(*values));
   bool *can_write = calloc(ctx->value_count, sizeof(*can_write));
   struct lco_mask_reg_assignment *assignment =
      calloc(ctx->value_count, sizeof(*assignment));
   if (!block_first || !flat_block || !governing || !flat_instr || !values ||
       !can_write || !assignment) {
      free(block_first);
      free(flat_block);
      free(governing);
      free(flat_instr);
      free(values);
      free(can_write);
      free(assignment);
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return emit_fail(ctx, "out of memory");
   }

   size_t position = 0;
   for (size_t b = 0; b < blocks; ++b) {
      block_first[b] = position;
      const struct lco_block *block = ctx->program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         flat_block[position] = (uint32_t)b;
         flat_instr[position] = block->instructions[i];
         ++position;
      }
   }
   block_first[blocks] = position;

   for (size_t p = 0; p < ctx->flat_count; ++p) {
      governing[p] = UINT32_MAX;
      if ((ctx->is_install[p] && !ctx->keeps[p]) ||
          !instruction_is_gated(ctx->flat[p].instr))
         continue;
      for (size_t v = 0; v < ctx->value_count; ++v)
         if (same_value(&ctx->values[v].value, &ctx->governing[p])) {
            governing[p] = (uint32_t)v;
            break;
         }
   }
   for (size_t v = 0; v < ctx->value_count; ++v) {
      values[v] = ctx->values[v].value;
      can_write[v] = compute_in_registers &&
                     values[v].kind == LCO_INDEX_TEMP &&
                     definition_can_write_register(ctx, &values[v]);
   }

   const struct lco_mask_reg_input input = {
      .program = ctx->program,
      .flat_count = ctx->flat_count,
      .block_count = blocks,
      .block_first = block_first,
      .flat_block = flat_block,
      .flat_instr = flat_instr,
      .governing = governing,
      .value_count = (unsigned)ctx->value_count,
      .values = values,
      .can_write_register = can_write,
   };
   struct lco_mask_reg_stats alloc_stats;
   const bool ok = lco_mask_reg_allocate(&input, assignment, &alloc_stats,
                                         ctx->error, ctx->error_size);
   if (ok) {
      for (size_t v = 0; v < ctx->value_count; ++v) {
         ctx->values[v].allocation = assignment[v];
         ctx->values[v].needed = assignment[v].needed;
      }
      ctx->fallback = alloc_stats.fallback;
      ctx->per_use_register = alloc_stats.fallback
                                 ? alloc_stats.per_use_register
                                 : (uint8_t)(LCO_PREDICATE_COUNT - 1);
      stats->slots = alloc_stats.registers;
      stats->peak_live_values = alloc_stats.peak_live;
      stats->spilled_values = alloc_stats.spilled;
      stats->fallback = alloc_stats.fallback;
      /* Record the decision where the validator can see it: pj2 only restates
       * these registers, so a pass that changes one and not the other would
       * otherwise be invisible until hardware ran it. */
      free(ctx->program->mask_registers);
      ctx->program->mask_registers =
         calloc(ctx->value_count, sizeof(*ctx->program->mask_registers));
      if (!ctx->program->mask_registers) {
         ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         emit_fail(ctx, "out of memory");
         free(block_first);
         free(flat_block);
         free(governing);
         free(flat_instr);
         free(values);
         free(can_write);
         free(assignment);
         return false;
      }
      for (size_t v = 0; v < ctx->value_count; ++v) {
         ctx->program->mask_registers[v].value = ctx->values[v].value;
         ctx->program->mask_registers[v].reg =
            assignment[v].spilled || assignment[v].phys >= LCO_MASK_REG_COUNT
               ? (uint8_t)LCO_MASK_REG_COUNT
               : assignment[v].phys;
      }
      ctx->program->mask_register_count = ctx->value_count;
   }

   free(block_first);
   free(flat_block);
   free(governing);
   free(flat_instr);
   free(values);
   free(can_write);
   free(assignment);
   return ok;
}

/* The register a value occupies at a position: its own, or the register its
 * spill reserved for this use, or LCO_MASK_REG_PER_USE when the whole program
 * fell back to copying before each gated instruction. */
static unsigned
value_register(const struct mask_value *value, size_t position)
{
   const struct lco_mask_reg_assignment *allocation = &value->allocation;
   if (!allocation->spilled)
      return allocation->phys;
   for (unsigned i = 0; i < allocation->gate_count; ++i) {
      if (allocation->gate_positions[i] < position)
         continue;
      /* The uses are in stream order, so the first one at or after the
       * position is the one this instruction runs under. */
      return allocation->gate_positions[i] == position
                ? allocation->gate_phys[i]
                : LCO_MASK_REG_PER_USE;
   }
   return LCO_MASK_REG_PER_USE;
}

/* Emit the copies that fill registers at this position.  A value that flows
 * into the block is copied before its first instruction, a value the program
 * computes is copied right after the instruction that computes it, and a value
 * the allocation left without a register is copied right before every
 * instruction it gates.  Everything here is placed by lco_mask_alloc.c, so the
 * emitter adds instructions and never decides where a value lives. */
static bool
emit_fills_at(struct emit_context *ctx, struct instr_list *list, size_t position,
              bool before, size_t block)
{
   const struct lco_instr *instr = ctx->flat[position].instr;
   const bool gated = instruction_is_gated(instr);
   for (size_t v = 0; v < ctx->value_count; ++v) {
      const struct mask_value *value = &ctx->values[v];
      if (!value->needed || value->allocation.writes_register)
         continue;
      unsigned reg = LCO_MASK_REG_COUNT;
      for (unsigned k = 0; k < value->allocation.emit_count; ++k) {
         const struct lco_mask_reg_point *point = &value->allocation.emit[k];
         if (point->position != position || point->before != before)
            continue;
         reg = value_register(value, block);
         break;
      }
      if (reg >= LCO_MASK_REG_COUNT && before && ctx->fallback && gated &&
          same_value(&value->value, &ctx->governing[position]))
         reg = ctx->per_use_register;
      if (reg >= LCO_MASK_REG_COUNT)
         continue;
      struct lco_instr *copy = make_slot_copy(value->value, reg);
      if (!copy || !list_push(list, copy)) {
         free(copy);
         return false;
      }
      ++ctx->fill_count;
   }
   return true;
}

/* The allocation hands its per-value arrays over; they go when the program
 * does, or when a second allocation replaces them. */
static void
free_allocations(struct emit_context *ctx)
{
   for (size_t v = 0; v < ctx->value_count; ++v) {
      free(ctx->values[v].allocation.gate_phys);
      free(ctx->values[v].allocation.gate_positions);
      free(ctx->values[v].allocation.emit);
      memset(&ctx->values[v].allocation, 0,
             sizeof(ctx->values[v].allocation));
   }
}

bool
lco_mask_emit(struct lco_program *program, struct lco_mask_emit_stats *stats,
              char *error, size_t error_size)
{
   struct lco_mask_emit_stats local = {0};
   struct emit_context ctx = {
      .program = program,
      .error = error,
      .error_size = error_size,
   };
   if (!stats)
      stats = &local;
   memset(stats, 0, sizeof(*stats));
   if (error && error_size)
      error[0] = '\0';


   for (size_t b = 0; b < program->block_count; ++b)
      ctx.flat_count += program->blocks[b]->instruction_count;
   if (ctx.flat_count == 0)
      return true;

   ctx.flat = calloc(ctx.flat_count, sizeof(*ctx.flat));
   ctx.governing = calloc(ctx.flat_count, sizeof(*ctx.governing));
   ctx.is_install = calloc(ctx.flat_count, sizeof(*ctx.is_install));
   ctx.keeps = calloc(ctx.flat_count, sizeof(*ctx.keeps));
   ctx.replaced = calloc(ctx.flat_count, sizeof(*ctx.replaced));
   ctx.alias = calloc(program->next_temp ? program->next_temp : 1,
                      sizeof(*ctx.alias));
   /* The value table is not limited to the four registers: a nested if has one
    * value per region, and the allocator is what decides which of them can
    * share a register.  LCO_MASK_MAX_DEPTH is the analysis' own bound. */
   ctx.values = calloc(LCO_MASK_MAX_VALUES, sizeof(*ctx.values));
   if (!ctx.flat || !ctx.governing || !ctx.is_install || !ctx.keeps ||
       !ctx.replaced || !ctx.alias || !ctx.values) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }
   for (uint32_t t = 0; t < program->next_temp; ++t)
      ctx.alias[t].kind = LCO_INDEX_UNDEF;

   size_t flat = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         ctx.flat[flat].block = block;
         ctx.flat[flat].instr = block->instructions[i];
         ctx.flat[flat].index = i;
         ++flat;
      }
   }

   /* A temporary with more than one definition is a variable the selector
    * updates in place (the loop's pending mask), not an SSA name; following its
    * copy chain would resolve every use to the last definition in the program,
    * which is the value a later block computes.  Count the definitions first so
    * only single-definition temporaries become aliases. */
   uint16_t *def_counts = ctx.def_counts =
      calloc(program->next_temp ? program->next_temp : 1, sizeof(*def_counts));
   if (!def_counts) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      const struct lco_instr *instr = ctx.flat[p].instr;
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (instr->defs[d].kind == LCO_INDEX_TEMP &&
             instr->defs[d].value < program->next_temp)
            ++def_counts[instr->defs[d].value];
   }

   /* Copies first: a value's identity is what the selector spelled, and the
    * install may name any link of the chain. */
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      const struct lco_instr *instr = ctx.flat[p].instr;
      if (instr->num_defs != 1 || !restates_source(instr))
         continue;
      const struct lco_index def = instr->defs[0];
      if (def.kind != LCO_INDEX_TEMP || def.value >= program->next_temp)
         continue;
      /* Masks travel in the scalar file; a vector copy is data, not a mask. */
      if (def.reg_class != LCO_REG_SGPR && def.reg_class != LCO_REG_LANE_MASK)
         continue;
      if (def_counts[def.value] != 1)
         continue;
      ctx.alias[def.value] = instr->srcs[0];
   }

   /* The instruction stream decides which value gates each instruction: it
    * starts at the live mask (p0 on entry) and changes where the selector used
    * to install a new one.  Two kinds of install cannot become a per-value
    * selector and have to stay physical writes to p0:
    *
    *   - an install whose source is an ordinary register (the geometry stage's
    *     per-emit window parks the mask in s11 and installs it back by name);
    *     a fixed register is not an SSA name, so the value model cannot name
    *     it;
    *   - an install of a value that a lane-writing instruction without a
    *     selector runs under (the SIO ring forms, see
    *     instruction_needs_p0_mask).
    *
    * Both are found by iterating: the second kind is only known once the walk
    * has named the values, and keeping an install changes the values the rest
    * of the block runs under. */
   struct lco_index physical[8];
   size_t physical_count = 0;
   bool changed = true;
   while (changed) {
      if (!scan_governing(&ctx, physical, physical_count, false, NULL))
         goto fail;
      changed = false;
      for (size_t p = 0; p < ctx.flat_count; ++p) {
         if (ctx.is_install[p] && !ctx.keeps[p])
            continue;
         if (!instruction_needs_p0_mask(ctx.flat[p].instr))
            continue;
         const struct lco_index value = ctx.governing[p];
         if (lco_flag_value(LCO_FLAG_MASK_EMIT_DEBUG))
            fprintf(stderr, "sio p=%zu op=%s gov kind=%d class=%d v=%u\n", p,
                    lco_opcode_infos[ctx.flat[p].instr->opcode].name,
                    (int)value.kind, (int)value.reg_class, value.value);
         if (is_predicate(&value))
            continue;
         bool known = false;
         for (size_t k = 0; k < physical_count; ++k)
            if (same_value(&physical[k], &value))
               known = true;
         if (known)
            continue;
         if (physical_count == sizeof(physical) / sizeof(physical[0])) {
            emit_fail(&ctx, "too many mask values need the live register");
            goto fail;
         }
         if (lco_flag_value(LCO_FLAG_MASK_EMIT_DEBUG))
            fprintf(stderr, "physical value kind=%d class=%d v=%u at %zu\n",
                    (int)value.kind, (int)value.reg_class, value.value, p);
         physical[physical_count++] = value;
         changed = true;
      }
   }
   if (!scan_governing(&ctx, physical, physical_count, physical_count > 0,
                       stats))
      goto fail;
   /* Collect the values, in the order the stream first needs them, and give
    * each one a lane-mask register.  The four registers are equally usable:
    * the mask the shader enters under is a predicate value like any other, and
    * it keeps p0 only while it is live. */
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      if (ctx.is_install[p] && !ctx.keeps[p])
         continue;
      const struct lco_index value = ctx.governing[p];
      bool known = false;
      for (size_t v = 0; v < ctx.value_count; ++v)
         if (same_value(&ctx.values[v].value, &value)) {
            known = true;
            break;
         }
      if (known)
         continue;
      if (!is_predicate(&value) && value.kind != LCO_INDEX_TEMP) {
         emit_fail(&ctx,
                   "a %s value gates block %zu instruction %zu (%s); the "
                   "emission needs a mask value",
                   value.kind == LCO_INDEX_CONSTANT ? "constant" : "undefined",
                   ctx.flat[p].block->index, ctx.flat[p].index,
                   lco_opcode_infos[ctx.flat[p].instr->opcode].name);
         goto fail;
      }
      if (ctx.value_count >= LCO_MASK_MAX_VALUES) {
         emit_fail(&ctx, "the program has more than %u mask values",
                   LCO_MASK_MAX_VALUES);
         goto fail;
      }
      ctx.values[ctx.value_count].value = value;
      ++ctx.value_count;
   }
   /* Compute the values into their registers where the instruction that
    * produces them can write one - that is what removes the copy.  It also
    * makes a value own its register from its definition, which is longer than
    * waiting for its first use, so a program whose masks are all produced
    * before the regions they gate holds more registers this way.  When that
    * costs a spill, the copies are the better trade - a register is worth more
    * than the instruction - so the allocation is redone with them. */
   if (!allocate_values(&ctx, stats, true))
      goto fail;
   if (stats->spilled_values || stats->fallback) {
      free_allocations(&ctx);
      if (!allocate_values(&ctx, stats, false))
         goto fail;
   }

   /* The gate has to exist before anything is rewritten. */
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      if (ctx.is_install[p] && !ctx.keeps[p])
         continue;
      const struct lco_instr *instr = ctx.flat[p].instr;
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      if (!instruction_is_gated(instr) || is_predicate(&ctx.governing[p]))
         continue;
      /* A pseudo copy has no encoding; the moves the lowering builds from it
       * carry the selector, and those are v_mov (which has the field). */
      if (!info->is_pseudo && !opcode_has_pj2(instr->opcode)) {
         emit_fail(&ctx,
                   "%s cannot name a mask register, so it cannot run under "
                   "the region mask",
                   info->name);
         goto fail;
      }
   }

   /* Build the new instruction lists before touching the program: from here
    * on nothing may fail, so a program the emitter refuses is not half
    * rewritten. */
   struct instr_list *lists = calloc(program->block_count, sizeof(*lists));
   if (!lists) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }
   bool out_of_memory = false;
   /* Merge values built from selects read their own register, so the register
    * needs a definition on every path.  A zero move in the entry block gives
    * it one: a lane's merge value is garbage until the select that commits its
    * exit, so only "defined" matters, not the initial contents. */
   struct lco_index *merge_inits = NULL;
   size_t merge_init_count = 0;
   size_t merge_init_capacity = 0;
   /* First find every value that a divergent region writes: those are the
    * merges.  All of their definitions have to become selects, including a
    * full-width copy on a path where the mask is the live mask, because the
    * validator does not allow one temporary to mix copy and ordinary
    * definitions.
    *
    * A copy converts as a whole, so a destination that sits next to a merge in
    * the same N-way copy becomes a select too - and a select reads its own
    * destination.  A loop preheader's "%32 = %32" is exactly that shape, so
    * the scan closes over instructions instead of over single destinations:
    * every destination of a converting copy is collected, and every collected
    * one gets the entry zero move.  Without this the preheader's select reads a
    * register no instruction wrote, which the validator reports as "use before
    * definition". */
   {
      const uint32_t temps = program->next_temp ? program->next_temp : 1;
      bool *merge_value = calloc(temps, sizeof(*merge_value));
      struct lco_index *merge_index = calloc(temps, sizeof(*merge_index));
      uint32_t *def_counts = calloc(temps, sizeof(*def_counts));
      struct lco_cfg cfg = {0};
      bool cfg_ready = false;
      if (!merge_value || !merge_index || !def_counts) {
         free(merge_value);
         free(merge_index);
         free(def_counts);
         out_of_memory = true;
      } else {
         count_temp_definitions(program, temps, def_counts);
         cfg_ready = lco_cfg_build(program, &cfg) && lco_cfg_compute_idom(&cfg);
      }
      /* Pass 1: the destinations a region copy writes, where the copy's result
       * is read after the region (see copy_value_needs_merge). */
      for (size_t p = 0; p < ctx.flat_count && !out_of_memory; ++p) {
         if (ctx.is_install[p])
            continue;
         const struct lco_instr *instr = ctx.flat[p].instr;
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (!info->is_pseudo || !info->is_value_copy ||
             !instruction_is_gated(instr) ||
             ctx.governing[p].kind != LCO_INDEX_TEMP ||
             ctx.governing[p].reg_class != LCO_REG_LANE_MASK)
            continue;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP ||
                def.reg_class != LCO_REG_VGPR || def.value >= temps ||
                merge_value[def.value])
               continue;
            if (!copy_value_needs_merge(&ctx, cfg_ready ? &cfg : NULL,
                                        def_counts, &def, &ctx.governing[p],
                                        ctx.flat[p].block->index, p))
               continue;
            merge_value[def.value] = true;
            merge_index[def.value] = def;
         }
      }
      /* Pass 2: close over the instructions that convert because one of their
       * destinations is a merge. */
      bool changed = true;
      while (changed && !out_of_memory) {
         changed = false;
         for (size_t p = 0; p < ctx.flat_count; ++p) {
            if (ctx.is_install[p])
               continue;
            const struct lco_instr *instr = ctx.flat[p].instr;
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            if (!info->is_pseudo || !info->is_value_copy ||
                !instruction_is_gated(instr))
               continue;
            bool converts = false;
            for (unsigned d = 0; d < instr->num_defs && !converts; ++d) {
               const struct lco_index def = instr->defs[d];
               converts = def.kind == LCO_INDEX_TEMP &&
                          def.reg_class == LCO_REG_VGPR &&
                          def.value < temps && merge_value[def.value];
            }
            if (!converts)
               continue;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP ||
                   def.reg_class != LCO_REG_VGPR || def.value >= temps ||
                   merge_value[def.value])
                  continue;
               merge_value[def.value] = true;
               merge_index[def.value] = def;
               changed = true;
            }
         }
      }
      /* The entry moves, in temporary order so the emitted block is stable. */
      for (uint32_t t = 0; t < temps && !out_of_memory; ++t) {
         if (!merge_value[t])
            continue;
         if (merge_init_count == merge_init_capacity) {
            const size_t capacity =
               merge_init_capacity ? merge_init_capacity * 2 : 8;
            struct lco_index *grown =
               realloc(merge_inits, capacity * sizeof(*grown));
            if (!grown) {
               out_of_memory = true;
               break;
            }
            merge_inits = grown;
            merge_init_capacity = capacity;
         }
         merge_inits[merge_init_count++] = merge_index[t];
      }
      free(merge_value);
      free(merge_index);
      free(def_counts);
      lco_cfg_finish(&cfg);
   }
   /* Rewrite the values the allocation computes into their register only now:
    * the merge decision above counts how many instructions define a mask value,
    * and the rewrite is what makes that count drop to zero. */
   compute_values_in_registers(&ctx);
   for (size_t p = 0; p < ctx.flat_count && !out_of_memory; ++p) {
      struct lco_block *block = ctx.flat[p].block;
      struct lco_instr *instr = ctx.flat[p].instr;
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      if (ctx.is_install[p] && !ctx.keeps[p])
         continue;
      /* The fill points the allocation asked for: a value that flows into this
       * block is copied at its entry, and one the program supplies by copying
       * is copied at the copy.  Both come from lco_mask_alloc.c, which placed
       * them where every instruction they cover is dominated. */
      if (!emit_fills_at(&ctx, &lists[block->index], p, true, block->index))
         out_of_memory = true;
      if (out_of_memory)
         break;
      /* A mask-gated value copy is a merge, not a write: build it with a
       * select so every lane commits its own value, instead of relying on the
       * union of the definitions' masks covering every lane that reads it. */
      bool merge_def = false;
      if (info->is_pseudo && info->is_value_copy &&
          instruction_is_gated(instr)) {
         for (size_t k = 0; k < merge_init_count && !merge_def; ++k)
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (same_value(&merge_inits[k], &instr->defs[d]))
                  merge_def = true;
      }
      if (merge_def) {
         struct lco_index mask = ctx.governing[p];
         /* The select's condition is a lane-mask operand the encoding needs as
          * a predicate register.  The value's register is exactly that, while
          * the value's own temporary may be allocated to an ordinary SGPR,
          * which the packer rejects. */
         if (mask.kind == LCO_INDEX_TEMP)
            for (size_t v = 0; v < ctx.value_count; ++v)
               if (same_value(&ctx.values[v].value, &mask)) {
                  const unsigned reg =
                     value_register(&ctx.values[v], block->index);
                  if (reg < LCO_MASK_REG_COUNT)
                     mask = predicate_value(reg);
                  else if (ctx.fallback)
                     mask = predicate_value(ctx.per_use_register);
                  break;
               }
         if (lco_flag_value(LCO_FLAG_MASK_EMIT_DEBUG))
            fprintf(stderr, "merge select mask kind=%d class=%d v=%u\n",
                    (int)mask.kind, (int)mask.reg_class, mask.value);
         /* The select reads its condition from a general scalar selector: the
          * field takes an ordinary register, and the scalar selector space maps
          * 0x7c..0x7f to the four lane-mask registers, so the value's own
          * register is named directly.  Only a constant has to be materialized
          * first. */
         if (mask.kind == LCO_INDEX_CONSTANT || mask.kind == LCO_INDEX_UNDEF) {
            const struct lco_index read =
               lco_temp(program, LCO_REG_LANE_MASK);
            struct lco_instr *mov = lco_instr_create(LCO_OPCODE_S_MOV_B32);
            if (mov) {
               mov->num_defs = 1;
               mov->defs[0] = read;
               mov->num_srcs = 1;
               mov->srcs[0] = mask;
            }
            if (!mov || !list_push(&lists[block->index], mov)) {
               free(mov);
               out_of_memory = true;
               break;
            }
            mask = read;
         }
         for (unsigned d = 0; d < instr->num_defs && !out_of_memory; ++d) {
            if (instr->defs[d].reg_class != LCO_REG_VGPR)
               continue;
            /* The select's value operands are VOP selectors, so a scalar source
             * (the non-uniform descriptor shaders merge one) has to reach a
             * VGPR first.  The copy it replaces was a v_mov, which accepted the
             * scalar directly. */
            struct lco_index value_src = instr->srcs[d];
            /* A constant is a VOP selector only when it fits the inline forms;
             * an arbitrary 32-bit literal has no encoding in this position,
             * while the v_mov it replaces accepted it.  Materialize both cases
             * into a VGPR. */
            const bool scalar_source =
               (value_src.kind == LCO_INDEX_TEMP ||
                value_src.kind == LCO_INDEX_FIXED) &&
               value_src.reg_class != LCO_REG_VGPR;
            if (value_src.kind == LCO_INDEX_CONSTANT) {
               const struct lco_index vgpr = lco_temp(program, LCO_REG_VGPR);
               struct lco_instr *mov =
                  lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
               if (mov) {
                  mov->num_defs = 1;
                  mov->defs[0] = vgpr;
                  mov->num_srcs = 1;
                  mov->srcs[0] = value_src;
               }
               if (!mov || !list_push(&lists[block->index], mov)) {
                  free(mov);
                  out_of_memory = true;
                  break;
               }
               value_src = vgpr;
            } else if (scalar_source) {
               const struct lco_index vgpr = lco_temp(program, LCO_REG_VGPR);
               struct lco_instr *mov = make_move(&vgpr, &value_src);
               if (!mov || !list_push(&lists[block->index], mov)) {
                  free(mov);
                  out_of_memory = true;
                  break;
               }
               value_src = vgpr;
            }
            const struct lco_index old =
               lco_temp(program, LCO_REG_VGPR);
            struct lco_instr *read = make_move(&old, &instr->defs[d]);
            if (!read || !list_push(&lists[block->index], read)) {
               free(read);
               out_of_memory = true;
               break;
            }
            struct lco_instr *select =
               make_select(&instr->defs[d], &value_src, &old, &mask);
            if (!select || !list_push(&lists[block->index], select)) {
               free(select);
               out_of_memory = true;
            }
         }
         if (out_of_memory)
            break;
         ctx.replaced[p] = true;
         free(instr);
         continue;
      }
      /* A gated instruction whose encoding takes one aligned VGPR quad (the
       * packed SIO export) cannot read merge values directly: each of them is
       * a variable with several definitions, so the four are not a register
       * group and the packer rejects the shader.  Copy them into a quad that
       * is one. */
      unsigned group = info->src_group_size;
      /* The packed SIO export encodes one aligned VGPR quad but declares no
       * source group, so it takes the same treatment. */
      if (info->format == LCO_FORMAT_SIOWRROT_IMM_C4)
         group = 4;
      if (group >= 2 &&
          group_copy_needed(&ctx, instr, group, merge_inits, merge_init_count)) {
         struct lco_instr *copy = make_group_copy(&ctx, instr, group);
         if (!copy || !list_push(&lists[block->index], copy)) {
            free(copy);
            out_of_memory = true;
            break;
         }
      }
      if (!list_push(&lists[block->index], instr)) {
         out_of_memory = true;
         break;
      }
      /* A value the program defines here is filled after its definition. */
      if (!emit_fills_at(&ctx, &lists[block->index], p, false, block->index))
         out_of_memory = true;
   }
   if (!out_of_memory && merge_init_count) {
      /* The entry setup stays in front: the ABI entry capture (and, for a
       * whole-quad shader, the "p0 = s_wqm_b32 %exact" that follows it) has to
       * be the first instructions of the entry block, and the validator says
       * so.  With no merge value the list already starts with it, and with
       * merge values it starts with the copies the rewrite emitted first, so
       * count the lead here instead of assuming zero. */
      size_t lead = 0;
      while (lead < lists[0].count &&
             (lists[0].items[lead]->is_entry_capture ||
              (lead > 0 &&
               lists[0].items[lead]->opcode == LCO_OPCODE_S_WQM_B32)))
         ++lead;
      struct lco_instr **items =
         malloc((merge_init_count + lists[0].count) * sizeof(*items));
      if (!items) {
         out_of_memory = true;
      } else {
         size_t made = 0;
         for (size_t k = 0; k < merge_init_count; ++k) {
            struct lco_instr *zero =
               lco_instr_create(LCO_OPCODE_V_MOV_IMM_B32);
            if (zero) {
               zero->num_defs = 1;
               zero->defs[0] = merge_inits[k];
               zero->num_srcs = 1;
               zero->srcs[0] = lco_constant(0);
            }
            if (!zero) {
               for (size_t j = 0; j < made; ++j)
                  free(items[j]);
               free(items);
               out_of_memory = true;
               break;
            }
            items[lead + k] = zero;
            ++made;
         }
         if (!out_of_memory) {
            if (lead)
               memcpy(items, lists[0].items, lead * sizeof(*items));
            if (lists[0].count > lead)
               memcpy(items + lead + merge_init_count, lists[0].items + lead,
                      (lists[0].count - lead) * sizeof(*items));
            free(lists[0].items);
            lists[0].items = items;
            lists[0].count += merge_init_count;
            lists[0].capacity = lists[0].count;
         }
      }
   }
   free(merge_inits);
   if (out_of_memory) {
      for (size_t b = 0; b < program->block_count; ++b)
         list_finish(&lists[b]);
      free(lists);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }

   /* Apply.  The installs are freed; every surviving instruction keeps its
    * identity (the validator resolves the entry capture through it). */
   for (size_t p = 0; p < ctx.flat_count; ++p)
      if (ctx.is_install[p] && !ctx.keeps[p])
         free(ctx.flat[p].instr);
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      free(block->instructions);
      block->instructions = lists[b].items;
      block->instruction_count = lists[b].count;
      block->instruction_capacity = lists[b].capacity;
   }
   free(lists);

   /* Set the selector.  Scalar instructions stay ungated: they are wave-wide
    * and the SOP forms have no field to name a mask with. */
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      if ((ctx.is_install[p] && !ctx.keeps[p]) || ctx.replaced[p])
         continue;
      struct lco_instr *instr = ctx.flat[p].instr;
      if (!instruction_is_gated(instr))
         continue;
      for (size_t v = 0; v < ctx.value_count; ++v)
         if (same_value(&ctx.values[v].value, &ctx.governing[p])) {
            const unsigned reg =
               value_register(&ctx.values[v], ctx.flat[p].block->index);
            /* pj2 = the register's number minus the predicate base: the
             * allocation decides the selector, not this loop. */
            instr->pj2 = reg < LCO_MASK_REG_COUNT ? (uint8_t)reg
                                                  : ctx.per_use_register;
            /* The value, not just its register: a later pass can move the
             * value and rewrite the selector without reconstructing what this
             * instruction runs under. */
            instr->exec_domain = ctx.values[v].value;
            ++stats->gated;
            break;
         }
   }

   stats->blocks = (unsigned)program->block_count;
   stats->values = (unsigned)ctx.value_count;
   stats->fills = ctx.fill_count;
   stats->copies_removed = drop_dead_copies(program);

   free(ctx.flat);
   free(ctx.governing);
   free(ctx.is_install);
   free(ctx.keeps);
   free(ctx.replaced);
   free(ctx.alias);
   free(ctx.def_counts);
   free_allocations(&ctx);
   free(ctx.values);
   return true;

fail:
   free(ctx.flat);
   free(ctx.governing);
   free(ctx.is_install);
   free(ctx.keeps);
   free(ctx.replaced);
   free(ctx.alias);
   free(ctx.def_counts);
   free_allocations(&ctx);
   free(ctx.values);
   return false;
}
