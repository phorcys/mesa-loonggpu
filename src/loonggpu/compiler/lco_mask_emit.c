/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_debug.h"
#include <time.h>
#include "lco_cfg.h"
#include "lco_ir.h"
#include "lco_effects.h"
#include "lco_resource_ssa.h"
#include "lco_mask.h"
#include "lco_passes.h"
#include "lco_ra_predicates.h"
#include "lco_ra_internal.h"
#include "lco_ra_verify.h"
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

/* Place instruction gate operands in p0..p3. Immutable bitmaps can go
 * straight to a predicate destination. Other bitmaps keep a scalar home
 * and are filled at the uses chosen by the predicate allocator. Fixed
 * operands constrain the available slots over their CFG lifetimes. */

struct mask_value {
   struct lco_index value;
   /* Which of the four lane-mask registers the value lives in, where the
    * register is filled, and whether the live range had to be split at block
    * boundaries.  lco_ra_predicates.c decides all of it; this file emits it.
    * pj2 is the register's number minus LCO_PREDICATE_BASE, so the allocation
    * owns the selector. */
   struct lco_mask_reg_assignment allocation;
   struct lco_index refill;
};

struct flat_pos {
   struct lco_block *block;
   struct lco_instr *instr;
   struct lco_instr *group_copy, *tied_copy;
   struct lco_index refill_gate;
   /* Position inside the block, for diagnostics. */
   size_t index;
};

struct instr_list {
   struct lco_instr **items;
   size_t count;
   size_t capacity;
};

struct operand_edit {
   struct lco_index *operand;
   struct lco_index original;
};

struct emit_context {
   struct lco_program *program;
   /* Surviving instructions retain their identity. Keep only the operands
    * changed before the new block lists are ready to publish. */
   struct operand_edit *edits;
   size_t edit_count;
   size_t edit_capacity;
   struct flat_pos *flat;
   size_t flat_count;
   uint32_t *governing; /* per instruction, UINT32_MAX for a wave-wide operation */
   uint32_t *temp_gate; /* gate table index + 1 for virtual gate operands */
   uint8_t *occupied;
   struct mask_value *values;
   size_t value_count;
   /* Per temporary: the value it is a copy of, UNDEF when it is a
    * definition. */
   struct lco_index *alias;
   /* Definitions per temporary: a temporary with more than one is a variable
    * the selector updates in place and is not aliased. */
   uint32_t *def_counts;
   /* Per temporary: its single definition, and whether some use of it cannot
    * name a predicate register as a source.  Filled once per emission;
    * definition_can_write_register() used to re-scan the whole stream twice for
    * every value (201 values x 2 x 3212 instructions on mask_depth200). */
   struct lco_instr **def_instr;
   bool *use_needs_source;
   /* Fills bucketed by flat position.  emit_fills_at() is asked once per
    * instruction and used to walk every value (201 on a deep mask shader) plus
    * its fill list to find the handful that belong to this position - 6.2 ms of
    * mask_depth200's emission.  The buckets make the walk proportional to the
    * fills at the position.  Allocated and freed in this file, in the same
    * edit (the tests account every net allocation per compile). */
   uint32_t *fill_start;
   uint32_t *fill_value;
   bool *fill_before;
   /* emit_fail() recorded a shape this emission does not describe.  Distinct
    * from an allocation failure: only the latter is LCO_FAILURE_OUT_OF_MEMORY. */
   bool refused;
   /* Copies the emission wrote, for the statistics. */
   unsigned fill_count;
   char *error;
   size_t error_size;
};

static bool
emit_fail(struct emit_context *ctx, const char *format, ...)
{
   ctx->refused = true;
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


/* A scalar snapshot survives later writes to its physical source. */
static struct lco_index
resolve_mask_home(const struct emit_context *ctx, struct lco_index index)
{
   struct lco_index result = index;
   for (unsigned steps = 0; steps < 64; ++steps) {
      if (result.kind != LCO_INDEX_TEMP ||
          result.value >= ctx->program->next_temp)
         break;
      const struct lco_index next = ctx->alias[result.value];
      if (next.kind != LCO_INDEX_TEMP)
         break;
      result = next;
   }
   return result;
}

static bool
rewrite_operand(struct emit_context *ctx, struct lco_index *operand,
                struct lco_index replacement)
{
   if (ctx->edit_count == ctx->edit_capacity) {
      size_t capacity = ctx->edit_capacity ? ctx->edit_capacity * 2 : 16;
      struct operand_edit *edits = realloc(ctx->edits, capacity * sizeof(*edits));
      if (!edits)
         return false;
      ctx->edits = edits;
      ctx->edit_capacity = capacity;
   }
   ctx->edits[ctx->edit_count++] = (struct operand_edit){operand, *operand};
   if (replacement.kind == LCO_INDEX_FIXED && operand->kind == LCO_INDEX_TEMP)
      replacement.value_id = operand->value_id;
   *operand = replacement;
   return true;
}

/* Fold a mask copy into its home.
 *
 * The selector spells "the parent mask" as a fresh value: "parent = s_and_b32
 * pparent, pparent" at the head of every region.  The alias table already knows
 * the value is a copy; this rewrites the ordinary reads of it (the mask
 * arithmetic and the branch conditions that name it), which leaves the copy
 * with no reader and lets drop_dead_copies() remove it.  On the 200-deep
 * nested-region fixture that is 200 of its 3258 instructions, and it also
 * shortens the mask arithmetic chains the emitter has to keep alive.
 *
 * Only lane-mask reads are rewritten: a vector or scalar data copy is not a
 * mask and its temporary is a real register with its own live range. */
static bool
fold_mask_copies(struct emit_context *ctx)
{
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      struct lco_instr *instr = ctx->flat[p].instr;
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         struct lco_index *src = &instr->srcs[s];
         if (src->kind != LCO_INDEX_TEMP ||
             src->reg_class != LCO_REG_LANE_MASK ||
             src->value >= ctx->program->next_temp)
            continue;
         struct lco_index home = resolve_mask_home(ctx, *src);
         home.modifiers = src->modifiers;
         if (home.kind != LCO_INDEX_TEMP || same_value(&home, src))
            continue;
         if (!rewrite_operand(ctx, src, home))
            return false;
      }
   }
   return true;
}

/* A definition that only restates its source: the selector's parent copies
 * ("s_mov pdst, psrc" and "s_and pdst, psrc, psrc"). */
static bool
restates_source(const struct lco_instr *instr)
{
   if (instr->num_srcs == 1 && !instr->srcs[0].modifiers &&
       (lco_opcode_infos[instr->opcode].is_value_copy ||
        instr->opcode == LCO_OPCODE_S_MOV_B32))
      return true;
   if (instr->opcode == LCO_OPCODE_S_AND_B32 && instr->num_srcs == 2 &&
       !instr->srcs[0].modifiers && !instr->srcs[1].modifiers)
      return same_value(&instr->srcs[0], &instr->srcs[1]);
   return false;
}

/* True when the instruction reads a register group that contains a value with
 * several definitions.  Such a value is a variable the allocator places on its
 * own, so the group is neither consecutive nor aligned; the instruction needs
 * the copy make_group_copy() builds.  The group is also needed when a member is
 * a merge destination: it gains the entry move the merge pre-pass emits, so it
 * is a variable even when the stream defined it once. */
static bool
group_copy_needed(const struct emit_context *ctx, const struct lco_instr *instr,
                  unsigned width)
{
   if (width < 2 || instr->num_srcs < width)
      return false;
   for (unsigned s = 0; s < width; ++s) {
      const struct lco_index src = instr->srcs[s];
      if (src.kind != LCO_INDEX_TEMP || src.value >= ctx->program->next_temp)
         return false;
      if (ctx->def_counts[src.value] > 1)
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
                unsigned first, unsigned width)
{
   const enum lco_opcode opcode =
      width == 1 ? LCO_OPCODE_P_COPY : lco_p_parallelcopy_for_width(width);
   if (opcode == LCO_OPCODE_COUNT)
      return NULL;
   struct lco_instr *copy = lco_instr_create(opcode);
   if (!copy)
      return NULL;
   copy->num_defs = width;
   copy->num_srcs = width;
   for (unsigned i = 0; i < width; ++i) {
      struct lco_index *src = &instr->srcs[first + i];
      const struct lco_index group =
         lco_temp(ctx->program, width == 1 ? src->reg_class : LCO_REG_VGPR);
      copy->defs[i] = group;
      copy->srcs[i] = *src;
      if (group.kind != LCO_INDEX_TEMP || !rewrite_operand(ctx, src, group)) {
         free(copy);
         return NULL;
      }
   }
   return copy;
}

/* A slot used as ordinary scalar data may never gate an instruction. Keep
 * it unavailable across its CFG lifetime and at every retained writer. */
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

/* Original instructions occur in input order in each partially built list.
 * The input blocks still own them until commit. */
static void
discard_lists(struct emit_context *ctx, struct instr_list *lists)
{
   size_t start = 0;
   for (size_t b = 0; b < ctx->program->block_count; ++b) {
      size_t p = start;
      start += ctx->program->blocks[b]->instruction_count;
      for (size_t i = 0; i < lists[b].count; ++i) {
         if (p < start && lists[b].items[i] == ctx->flat[p].instr)
            ++p;
         else
            free(lists[b].items[i]);
      }
      free(lists[b].items);
   }
   free(lists);
}

/* "pN = s_mov_b32 V": put V where the hardware can select it. */
static struct lco_instr *
make_slot_copy(struct lco_index value, struct lco_index destination)
{
   struct lco_instr *copy = lco_instr_create(LCO_OPCODE_S_MOV_B32);
   if (!copy)
      return NULL;
   copy->is_gate_fill = true;
   copy->num_defs = 1;
   copy->defs[0] = destination;
   copy->num_srcs = 1;
   copy->srcs[0] = value;
   return copy;
}

/* Remove dead copies left by alias folding and direct predicate definitions. */
static unsigned
drop_dead_copies(struct lco_program *program, const struct lco_cfg *cfg)
{
   unsigned removed = 0;
   const uint32_t temps = program->next_temp;
   const size_t words = temps ? ((size_t)temps + 63) / 64 : 0;
   /* The use set is rebuilt once per round: testing a copy's definition against
    * it is a bit test, where the per-candidate whole-program scan this replaces
    * was the emission's largest single phase (10.0 ms of mask_depth200's
    * 28.5 ms).  The classes are kept beside the bits so the test stays exactly
    * same_value()'s (kind, class, value), not just "some temporary with this
    * number is read". */
   uint64_t *used = words ? calloc(words, sizeof(*used)) : NULL;
   uint8_t *used_class = temps ? malloc((size_t)temps) : NULL;
   if (words && (!used || !used_class)) {
      free(used);
      free(used_class);
      return removed;
   }
   /* A scalar mask copy also writes SCC. Keep it when a branch or an
    * immediate carry on any successor observes that condition code. */
   struct lco_resource_live *scc = calloc(program->block_count, sizeof(*scc));
   if (!scc || !cfg->resolvable) {
      free(scc);
      free(used);
      free(used_class);
      return removed;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         lco_resource_live_add(&scc[b], lco_instr_reads_scc(ins), lco_instr_defines_scc(ins));
      }
   }
   lco_resource_live_solve(cfg, scc);
   bool changed = true;
   for (unsigned round = 0; changed && round < 8; ++round) {
      changed = false;
      if (words)
         memset(used, 0, words * sizeof(*used));
      if (temps)
         memset(used_class, 0xff, (size_t)temps);
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *scan = block->instructions[i];
            for (unsigned s = 0; s <= scan->num_srcs; ++s) {
               const struct lco_index src = s == scan->num_srcs ? scan->gate : scan->srcs[s];
               if (src.kind != LCO_INDEX_TEMP || src.value >= temps)
                  continue;
               used[src.value >> 6] |= 1ull << (src.value & 63);
               used_class[src.value] = (uint8_t)src.reg_class;
            }
         }
      }
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         bool condition_live = scc[b].out != 0;
         for (size_t i = block->instruction_count; i-- > 0;) {
            struct lco_instr *instr = block->instructions[i];
            const bool sets_condition = lco_instr_defines_scc(instr);
            const struct lco_index def = instr->defs[0];
            if (!restates_source(instr) || instr->num_defs != 1 ||
                instr->is_entry_capture || def.kind != LCO_INDEX_TEMP ||
                (sets_condition && condition_live) || def.value >= temps ||
                ((used[def.value >> 6] >> (def.value & 63)) & 1ull &&
                 used_class[def.value] == (uint8_t)def.reg_class)) {
               condition_live = lco_instr_reads_scc(instr) || (condition_live && !sets_condition);
               continue;
            }
            lco_block_remove_instr_at(block, i);
            free(instr);
            ++removed;
            changed = true;
         }
      }
   }
   free(scc);
   free(used);
   free(used_class);
   return removed;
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
/* Fill the per-temporary summary the register-source question reads.  One pass
 * over the stream instead of two whole-program scans per value. */
static bool
fill_def_summary(struct emit_context *ctx)
{
   const uint32_t temps = ctx->program->next_temp;
   ctx->def_instr = calloc(temps ? temps : 1, sizeof(*ctx->def_instr));
   ctx->use_needs_source = calloc(temps ? temps : 1,
                                  sizeof(*ctx->use_needs_source));
   if (!ctx->def_instr || !ctx->use_needs_source)
      return false;
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      const struct lco_instr *instr = ctx->flat[p].instr;
      for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
         const struct lco_index def = lco_instr_write_operand(instr, d);
         if (def.kind != LCO_INDEX_TEMP || def.value >= temps)
            continue;
         /* Keep multiple writers distinct from an undefined temporary. */
         ctx->def_instr[def.value] = (struct lco_instr *)instr;
      }
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         const struct lco_index src = instr->srcs[s];
         if (src.kind != LCO_INDEX_TEMP || src.value >= temps)
            continue;
         /* A single scalar copy lowers to s_mov_b32, which reads a
          * predicate directly. Parallel copies retain their tuple contract. */
         if (!lco_ra_source_accepts_predicate(instr, s))
            ctx->use_needs_source[src.value] = true;
      }
   }
   return true;
}

static bool
definition_can_write_register(const struct emit_context *ctx,
                              const struct lco_index *value)
{
   if (value->kind != LCO_INDEX_TEMP || value->value >= ctx->program->next_temp ||
       ctx->use_needs_source[value->value] || ctx->def_counts[value->value] != 1)
      return false;
   return lco_ra_def_accepts_predicate(ctx->def_instr[value->value]);
}

/* Rewrite the values the allocation computed straight into their register: the
 * producing instruction writes the register, and every read of the temporary
 * becomes a read of that register.  Nothing is copied, so the value owns the
 * register from its definition on - which is exactly the live range the
 * allocation used. */
static bool
rewrite_register_operand(struct emit_context *ctx, struct lco_index *operand)
{
   if (operand->kind != LCO_INDEX_TEMP || operand->value >= ctx->program->next_temp ||
       !ctx->temp_gate[operand->value])
      return true;
   const struct mask_value *value = &ctx->values[ctx->temp_gate[operand->value] - 1];
   if (value->value.reg_class != operand->reg_class || !value->allocation.writes_register)
      return true;
   if (operand->reg_class == LCO_REG_LANE_MASK)
      return true;
   struct lco_index mask = *operand;
   mask.reg_class = LCO_REG_LANE_MASK;
   return rewrite_operand(ctx, operand, mask);
}

static bool
compute_values_in_registers(struct emit_context *ctx)
{
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      struct lco_instr *instr = ctx->flat[p].instr;
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (!rewrite_register_operand(ctx, &instr->defs[d]))
            return false;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (!rewrite_register_operand(ctx, &instr->srcs[s]))
            return false;
   }
   return true;
}

/* Give every value a lane-mask register.  The allocation itself is
 * lco_ra_predicates.c; this builds the description it needs - the flattened
 * stream, which position belongs to which block, and which value gates each
 * position - and keeps the result next to the value.
 *
 * PJ2 requires a physical predicate. Ordinary data reads, including branch
 * tests, can use either the predicate file or the scalar home. */
static bool
allocate_values(struct emit_context *ctx, const struct lco_cfg *cfg,
                struct lco_mask_emit_stats *stats)
{
   if (!ctx->value_count)
      return true;
   const size_t blocks = ctx->program->block_count;
   size_t *block_first = calloc(blocks + 1, sizeof(*block_first));
   uint32_t *flat_block = calloc(ctx->flat_count, sizeof(*flat_block));
   struct lco_instr **flat_instr =
      calloc(ctx->flat_count, sizeof(*flat_instr));
   struct lco_index *values = calloc(ctx->value_count, sizeof(*values));
   bool *can_write = calloc(ctx->value_count, sizeof(*can_write));
   struct lco_mask_reg_assignment *assignment =
      calloc(ctx->value_count, sizeof(*assignment));
   if (!block_first || !flat_block || !flat_instr || !values ||
       !can_write || !assignment) {
      free(block_first);
      free(flat_block);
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

   for (size_t v = 0; v < ctx->value_count; ++v) {
      values[v] = ctx->values[v].value;
      can_write[v] = values[v].kind == LCO_INDEX_TEMP &&
                     definition_can_write_register(ctx, &values[v]);
   }

   const struct lco_mask_reg_input input = {
      .cfg = cfg,
      .program = ctx->program,
      .flat_count = ctx->flat_count,
      .block_count = blocks,
      .block_first = block_first,
      .flat_block = flat_block,
      .flat_instr = flat_instr,
      .governing = ctx->governing,
      .occupied = ctx->occupied,
      .value_count = (unsigned)ctx->value_count,
      .values = values,
      .can_write_register = can_write,
   };
   struct lco_mask_reg_stats alloc_stats;
   const bool ok = lco_ra_place_predicates(&input, assignment, &alloc_stats,
                                         ctx->error, ctx->error_size);
   if (alloc_stats.failure == LCO_MASK_ALLOC_FAILURE_EXHAUSTED)
      ctx->program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
   if (alloc_stats.failure == LCO_MASK_ALLOC_FAILURE_OUT_OF_MEMORY)
      ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   if (ok) {
      for (size_t v = 0; v < ctx->value_count; ++v)
         ctx->values[v].allocation = assignment[v];
      stats->peak_live_values = alloc_stats.peak_live;

   }

   free(block_first);
   free(flat_block);
   free(flat_instr);
   free(values);
   free(can_write);
   free(assignment);
   return ok;
}

static bool
collect_values(struct emit_context *ctx, unsigned fixed_writes)
{
   uint32_t physical[LCO_PREDICATE_COUNT] = {0};
   for (size_t p = 0; p < ctx->flat_count; ++p) {
      struct lco_instr *instr = ctx->flat[p].instr;
      ctx->governing[p] = UINT32_MAX;
      if (!lco_instr_accepts_gate(instr))
         continue;
      struct lco_index gate = instr->gate;
      if (gate.kind == LCO_INDEX_UNDEF)
         gate = lco_predicate(0);
      else if (gate.kind == LCO_INDEX_TEMP && gate.value < ctx->program->next_temp &&
               !gate.modifiers && (gate.reg_class == LCO_REG_LANE_MASK ||
                                   gate.reg_class == LCO_REG_SGPR)) {
         gate = resolve_mask_home(ctx, gate);
         if (!(fixed_writes & 1) && lco_fixed_predicate_bit(resolve_alias(ctx, gate)) == 1)
            gate = lco_predicate(0);
      }

      /* General liveness and residency must see the same temporary after
       * folding an alias. A temporary keeps its own value-table identity. */
      if (instr->gate.kind == LCO_INDEX_TEMP && !same_value(&instr->gate, &gate)) {
         if (!rewrite_operand(ctx, &instr->gate, gate)) {
            ctx->program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            return emit_fail(ctx, "out of memory");
         }
      }

      uint32_t *id;
      if (is_predicate(&gate) && !gate.modifiers) {
         id = &physical[gate.value - LCO_PREDICATE_BASE];
      } else if (gate.kind == LCO_INDEX_TEMP && gate.value < ctx->program->next_temp &&
                 !gate.modifiers && (gate.reg_class == LCO_REG_LANE_MASK ||
                                     gate.reg_class == LCO_REG_SGPR)) {
         id = &ctx->temp_gate[gate.value];
      } else {
         return emit_fail(ctx, "invalid gate at bb%u instruction %zu",
                          ctx->flat[p].block->index, ctx->flat[p].index);
      }
      if (!*id) {
         if (ctx->value_count >= LCO_MASK_MAX_VALUES)
            return emit_fail(ctx, "more than %u gate values", LCO_MASK_MAX_VALUES);
         ctx->values[ctx->value_count].value = gate;
         *id = ++ctx->value_count;
      } else if (ctx->values[*id - 1].value.reg_class != gate.reg_class) {
         return emit_fail(ctx, "inconsistent register class of gate %u", gate.value);
      }
      ctx->governing[p] = *id - 1;
   }
   return true;
}

/* Emit the copies that fill registers at this position.  A value that flows
 * into the block is copied before its first instruction, a value the program
 * computes is copied right after the instruction that computes it, and a value
 * the allocation left without a register is copied right before every
 * instruction it gates.  Everything here is placed by lco_ra_predicates.c, so the
 * emitter adds instructions and never decides where a value lives. */
/* One pass over the allocation's fill points, bucketed by position.  fill_start
 * has flat_count + 1 entries: the entries for position p are
 * fill_value[fill_start[p] .. fill_start[p + 1]). */
static bool
build_fill_buckets(struct emit_context *ctx)
{
   const size_t positions = ctx->flat_count;
   ctx->fill_start = calloc(positions + 1, sizeof(*ctx->fill_start));
   if (!ctx->fill_start)
      return false;
   size_t entries = 0;
   for (size_t v = 0; v < ctx->value_count; ++v) {
      const struct mask_value *value = &ctx->values[v];
      if (!value->allocation.needed || value->allocation.writes_register)
         continue;
      for (unsigned k = 0; k < value->allocation.emit_count; ++k) {
         const size_t position = value->allocation.emit[k].position;
         if (position < positions)
            ++ctx->fill_start[position + 1];
      }
      entries += value->allocation.emit_count;
   }
   for (size_t p = 0; p < positions; ++p)
      ctx->fill_start[p + 1] += ctx->fill_start[p];
   ctx->fill_value = calloc(entries ? entries : 1, sizeof(*ctx->fill_value));
   ctx->fill_before = calloc(entries ? entries : 1, sizeof(*ctx->fill_before));
   uint32_t *cursor = calloc(positions ? positions : 1, sizeof(*cursor));
   if (!ctx->fill_value || !ctx->fill_before || !cursor) {
      free(cursor);
      return false;
   }
   for (size_t v = 0; v < ctx->value_count; ++v) {
      const struct mask_value *value = &ctx->values[v];
      if (!value->allocation.needed || value->allocation.writes_register)
         continue;
      for (unsigned k = 0; k < value->allocation.emit_count; ++k) {
         const struct lco_mask_reg_point *point = &value->allocation.emit[k];
         if (point->position >= positions)
            continue;
         const size_t slot = ctx->fill_start[point->position] +
                             cursor[point->position]++;
         ctx->fill_value[slot] = (uint32_t)v;
         ctx->fill_before[slot] = point->before;
      }
   }
   free(cursor);
   return true;
}

static bool
emit_fills_at(struct emit_context *ctx, struct instr_list *list, size_t position,
              bool before)
{
   if (!ctx->fill_start)
      return emit_fail(ctx, "the fill buckets were not built");
   const size_t first = ctx->fill_start[position];
   const size_t last = ctx->fill_start[position + 1];
   for (size_t slot = first; slot < last; ++slot) {
      const size_t v = ctx->fill_value[slot];
      struct mask_value *value = &ctx->values[v];
      if (ctx->fill_before[slot] != before)
         continue;
      struct lco_instr *copy = make_slot_copy(value->value, value->refill);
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
      free(ctx->values[v].allocation.emit);
      memset(&ctx->values[v].allocation, 0,
             sizeof(ctx->values[v].allocation));
   }
}

static bool
place_predicates(struct lco_program *program, struct lco_mask_emit_stats *stats,
              char *error, size_t error_size)
{
   struct timespec prof_entry;
   const bool prof_on = lco_flag_value(LCO_FLAG_MASK_TIME) != NULL;
   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof_entry);
   struct lco_cfg alias_cfg = {0};
   const uint32_t original_next_temp = program->next_temp;
   program->failure = LCO_FAILURE_NONE;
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
   if (ctx.flat_count == 0) {
      return true;
   }

   ctx.flat = calloc(ctx.flat_count, sizeof(*ctx.flat));
   ctx.governing = calloc(ctx.flat_count, sizeof(*ctx.governing));
   ctx.occupied = calloc(ctx.flat_count, 1);
   ctx.alias = calloc(program->next_temp ? program->next_temp : 1,
                      sizeof(*ctx.alias));
   /* The value table is not limited to the four registers: a nested if has one
    * value per region, and the allocator is what decides which of them can
    * share a register. */
   ctx.values = calloc(MIN2(ctx.flat_count, LCO_MASK_MAX_VALUES), sizeof(*ctx.values));
   ctx.temp_gate = calloc(MAX2(program->next_temp, 1), sizeof(*ctx.temp_gate));
   if (!ctx.flat || !ctx.governing ||
       !ctx.temp_gate || !ctx.alias || !ctx.values || !ctx.occupied) {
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
         struct lco_instr *instr = block->instructions[i];
         ctx.flat[flat].block = block;
         ctx.flat[flat].instr = instr;
         ctx.flat[flat].index = i;
         ++flat;
      }
   }

   /* A temporary with more than one definition is a variable the selector
    * updates in place (the loop's pending mask), not an SSA name; following its
    * copy chain would resolve every use to the last definition in the program,
    * which is the value a later block computes.  Count the definitions first so
    * only single-definition temporaries become aliases. */
   uint32_t *def_counts = ctx.def_counts =
      calloc(program->next_temp ? program->next_temp : 1, sizeof(*def_counts));
   size_t *def_positions =
      malloc((program->next_temp ? program->next_temp : 1) *
             sizeof(*def_positions));

   if (!def_counts || !def_positions) {
      free(def_positions);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }
   for (uint32_t t = 0; t < program->next_temp; ++t)
      def_positions[t] = SIZE_MAX;
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      const struct lco_instr *instr = ctx.flat[p].instr;
      for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
         const struct lco_index def = lco_instr_write_operand(instr, d);
         if (def.kind == LCO_INDEX_TEMP && def.value < program->next_temp) {
            ++def_counts[def.value];
            def_positions[def.value] = p;
         }
      }
   }
   if (!lco_cfg_build(program, &alias_cfg)) {
      free(def_positions);
      goto oom;
   }
   if (!alias_cfg.resolvable) {
      free(def_positions);
      emit_fail(&ctx, "mask operands require resolved control flow");
      goto fail;
   }
   unsigned fixed_writes = 0, fixed_reads = 0;
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      const struct lco_instr *instr = ctx.flat[p].instr;
      unsigned writes = lco_instr_predicate_writes(instr);
      if (util_bitcount(writes) > 1) {
         free(def_positions);
         emit_fail(&ctx, "%s writes multiple mask registers", lco_opcode_infos[instr->opcode].name);
         goto fail;
      }
      fixed_writes |= writes;
      fixed_reads |= lco_instr_predicate_reads(instr);
   }
   if (!lco_cfg_compute_idom(&alias_cfg)) {
      free(def_positions);
      goto oom;
   }
   /* Hand-written physical inputs have the same initialization contract as
    * the packed program. Only p0 is available at launch. */
   if ((fixed_reads & ~1u) &&
       !lco_check_predicate_uses(program, &alias_cfg, false, ctx.error, ctx.error_size)) {
      free(def_positions);
      goto fail;
   }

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
      const struct lco_index source = instr->srcs[0];
      if (lco_fixed_predicate_bit(source) &&
          ((fixed_writes & 1) || source.value != LCO_PREDICATE_BASE))
         continue;
      if (source.kind == LCO_INDEX_TEMP) {
         if (source.value >= program->next_temp ||
             def_counts[source.value] != 1)
            continue;
         const size_t source_position = def_positions[source.value];
         const size_t def_block = ctx.flat[p].block->index;
         const size_t source_block = ctx.flat[source_position].block->index;
         const bool source_dominates =
            source_block == def_block ? source_position < p
                                      : lco_cfg_dominates(
                                           &alias_cfg, source_block, def_block);
         if (!source_dominates)
            continue;
      }
      ctx.alias[def.value] = source;
   }
   /* The alias table is complete: fold the reads of every mask copy into the
    * value it restates, so the copy itself becomes dead. */
   free(def_positions);
   if (!fold_mask_copies(&ctx))
      goto oom;

   struct timespec prof[8];
   if (prof_on)
      prof[0] = prof_entry;
   if (!collect_values(&ctx, fixed_writes))
      goto fail;
   const size_t gate_values = ctx.value_count;
   if (!fill_def_summary(&ctx))
      goto oom;
   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof[1]);
   /* Collect the values, in the order the stream first needs them, and give
    * each one a lane-mask register.  The four registers are equally usable:
    * the mask the shader enters under is a predicate value like any other, and
    * it keeps p0 only while it is live. */
   if (!lco_predicate_occupancy(program, &alias_cfg, ctx.occupied))
      goto oom;
   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof[2]);
   (void)lco_cfg_compute_layout(&alias_cfg);
   if (!allocate_values(&ctx, &alias_cfg, stats))
      goto fail;
   for (size_t v = 0; v < gate_values; ++v) {
      struct mask_value *value = &ctx.values[v];
      /* All reaching fills of a resident gate write the same virtual word.
       * Allocate its name before visiting any predecessor in layout order. */
      if (!value->allocation.writes_register &&
          value->allocation.emit_count) {
         value->refill = lco_temp(program, LCO_REG_LANE_MASK);
         if (value->refill.kind != LCO_INDEX_TEMP)
            goto oom;
      }
   }
   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof[3]);

   /* Prepare the replacement lists while the blocks still own the originals. */
   if (!build_fill_buckets(&ctx))
      goto oom;
   struct instr_list *lists = calloc(program->block_count, sizeof(*lists));
   if (!lists) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      emit_fail(&ctx, "out of memory");
      goto fail;
   }
   bool out_of_memory = !compute_values_in_registers(&ctx);
   for (size_t p = 0; p < ctx.flat_count && !out_of_memory; ++p) {
      struct lco_block *block = ctx.flat[p].block;
      struct lco_instr *instr = ctx.flat[p].instr;
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      /* The fill points the allocation asked for: a value that flows into this
       * block is copied at its entry, and one the program supplies by copying
       * is copied at the copy.  Both come from lco_ra_predicates.c, which placed
       * them where every instruction they cover is dominated. */
      if (!emit_fills_at(&ctx, &lists[block->index], p, true))
         out_of_memory = true;
      if (out_of_memory)
         break;
      /* A split refill starts at a gate in this block. The split plan
       * emits another definition at the first gate in every other block. */
      if (ctx.governing[p] != UINT32_MAX)
         ctx.flat[p].refill_gate = ctx.values[ctx.governing[p]].refill;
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
      unsigned tied_width = 0;
      unsigned tied = 0;
      if (info->two_address_src >= 0) {
         tied = info->two_address_src;
         const unsigned end = tied + MAX2(info->def_group_size, 1);
         /* A destructive operand needs its own temporary when mask
          * lowering leaves several reaching definitions of the input. */
         for (unsigned s = tied; s < end && !tied_width; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= original_next_temp)
               continue;
            if (ctx.def_counts[src.value] > 1)
               tied_width = end - tied;
         }
      }
      const bool tied_in_group = tied_width && tied < group;
      if (tied_in_group ||
          group_copy_needed(&ctx, instr, group)) {
         const unsigned width = tied_in_group ? MAX2(group, tied + tied_width) : group;
         struct lco_instr *copy = make_group_copy(&ctx, instr, 0, width);
         if (!copy || !list_push(&lists[block->index], copy)) {
            free(copy);
            out_of_memory = true;
            break;
         }
         ctx.flat[p].group_copy = copy;
      }
      if (tied_width && !tied_in_group) {
         struct lco_instr *copy = make_group_copy(&ctx, instr, tied, tied_width);
         if (!copy || !list_push(&lists[block->index], copy)) {
            free(copy);
            out_of_memory = true;
            break;
         }
         ctx.flat[p].tied_copy = copy;
      }
      if (!list_push(&lists[block->index], instr)) {
         out_of_memory = true;
         break;
      }
      /* A value the program defines here is filled after its definition. */
      if (!emit_fills_at(&ctx, &lists[block->index], p, false))
         out_of_memory = true;
   }
   if (out_of_memory) {
      discard_lists(&ctx, lists);
      if (ctx.refused)
         goto fail;
      goto oom;
   }

   /* Publish after all fallible operand and instruction edits succeed. */
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      free(block->instructions);
      block->instructions = lists[b].items;
      block->instruction_count = lists[b].count;
      block->instruction_capacity = lists[b].capacity;
   }
   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof[4]);
   free(lists);

   /* Set the selector.  Scalar instructions stay ungated: they are wave-wide
    * and the SOP forms have no field to name a mask with. */
   for (size_t p = 0; p < ctx.flat_count; ++p) {
      struct lco_instr *instr = ctx.flat[p].instr;
      if (!lco_instr_accepts_gate(instr))
         continue;
      if (ctx.flat[p].refill_gate.kind != LCO_INDEX_UNDEF) {
         instr->gate = ctx.flat[p].refill_gate;
      } else if (ctx.values[ctx.governing[p]].allocation.writes_register) {
         instr->gate.reg_class = LCO_REG_LANE_MASK;
      } else {
         instr->gate = ctx.values[ctx.governing[p]].value;
      }
      if (ctx.flat[p].group_copy)
         ctx.flat[p].group_copy->gate = instr->gate;
      if (ctx.flat[p].tied_copy)
         ctx.flat[p].tied_copy->gate = instr->gate;
      ++stats->gated;
   }

   if (prof_on)
      clock_gettime(CLOCK_MONOTONIC, &prof[5]);
   stats->blocks = (unsigned)program->block_count;
   for (size_t v = 0; v < gate_values; ++v)
      stats->values += ctx.values[v].allocation.needed;
   stats->fills = ctx.fill_count;
   stats->copies_removed = drop_dead_copies(program, &alias_cfg);
   /* What the dead-code pass after this emission needs to know: did the stream
    * gain, lose or rewrite an instruction?  pj2-only changes are not movements,
    * and a removal that a fill exactly cancels still counts - the count alone
    * cannot tell either case apart. */
   stats->changed_instructions = ctx.fill_count || stats->copies_removed;
   for (size_t p = 0; p < ctx.flat_count && !stats->changed_instructions; ++p)
      stats->changed_instructions = ctx.flat[p].group_copy || ctx.flat[p].tied_copy;
   if (prof_on) {
      clock_gettime(CLOCK_MONOTONIC, &prof[6]);
      static const char *const phase_names[6] = { "setup", "scan",
                                                 "allocate", "fills",
                                                 "selectors", "drop" };
      fprintf(stderr, "mask-time:");
      for (int i = 0; i < 6; ++i) {
         const long us = (prof[i + 1].tv_sec - prof[i].tv_sec) * 1000000L +
                         (prof[i + 1].tv_nsec - prof[i].tv_nsec) / 1000L;
         fprintf(stderr, " %s=%.1fms", phase_names[i], us / 1000.0);
      }
      fprintf(stderr, "%c", 10);
   }

   bool success = true;
   goto finish;

oom:
   program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   emit_fail(&ctx, "out of memory");
fail:
   success = false;
   if (program->failure == LCO_FAILURE_NONE)
      program->failure = LCO_FAILURE_UNSUPPORTED;
   while (ctx.edit_count) {
      const struct operand_edit edit = ctx.edits[--ctx.edit_count];
      *edit.operand = edit.original;
   }
   program->next_temp = original_next_temp;
finish:
   lco_cfg_finish(&alias_cfg);
   free(ctx.edits);
   free(ctx.flat);
   free(ctx.governing);
   free(ctx.temp_gate);
   free(ctx.occupied);
   free(ctx.alias);
   free(ctx.def_counts);
   /* The per-temporary summary (review: this is the 17-byte calloc that leaked
    * once per compile -- the alloc accounting in the tests caught it). */
   free(ctx.def_instr);
   free(ctx.use_needs_source);
   free(ctx.fill_start);
   free(ctx.fill_value);
   free(ctx.fill_before);
   free_allocations(&ctx);
   free(ctx.values);
   return success;
}

static bool
emit_gates(struct lco_program *program, struct lco_mask_emit_stats *stats,
              char *error, size_t error_size)
{
   struct lco_program logical;
   if (!lco_program_clone(program, &logical)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory copying logical predicate operands");
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         block->instructions[i]->mask_origin = i + 1;
   }
   bool ok = place_predicates(program, stats, error, error_size);
   if (ok) {
      enum lco_failure_reason failure = lco_verify_gate_placement(&logical, program, error, error_size);
      if (failure == LCO_FAILURE_NONE && !lco_program_has_virtual_gates(program) &&
          !lco_verify_predicates(program, error, error_size))
         failure = program->failure;
      if (failure != LCO_FAILURE_NONE) {
         lco_program_finish(program);
         *program = logical;
         program->failure = failure;
         if (failure == LCO_FAILURE_OUT_OF_MEMORY && error && error_size)
            snprintf(error, error_size, "out of memory verifying predicate placement");
         return false;
      }
   }
   lco_program_finish(&logical);
   return ok;
}

bool
lco_prepare_instruction_gates(struct lco_program *program, bool *changed, char *error, size_t error_size)
{
   struct lco_mask_emit_stats mask_stats;
   char mask_error[192] = {0};
   /* Where the exec-mask segment's time actually goes: this call is the whole
    * of the pass except the dead-code pass lco_compile.c runs after it, so the
    * segment minus this number is that pass (review round 11: the earlier
    * "DCE 19-21 ms" estimate was wrong). */
   struct timespec started;
   const bool timed = lco_flag_value(LCO_FLAG_MASK_TIME) != NULL;
   if (timed)
      clock_gettime(CLOCK_MONOTONIC, &started);

   const bool emitted =
      emit_gates(program, &mask_stats, mask_error, sizeof(mask_error));
   if (timed) {
      struct timespec now;
      clock_gettime(CLOCK_MONOTONIC, &now);
      fprintf(stderr, "exec-insert: emit=%.2fms%c",
              ((now.tv_sec - started.tv_sec) * 1000.0) +
                 (now.tv_nsec - started.tv_nsec) / 1e6,
              10);
   }
   if (!emitted) {
      if (lco_flag_value(LCO_FLAG_MASK_EMIT_STATS))
         fprintf(stderr, "mask-emit: refused: %s%c",
                 mask_error[0] ? mask_error : "unknown reason", 10);
      if (error && error_size)
         snprintf(error, error_size, "the mask emission: %s",
                  mask_error[0] ? mask_error : "unknown reason");
      return false;
   }
   if (lco_debug_enabled(LCO_DEBUG_MASK_MODEL))
      fprintf(stderr, "mask-model: verified predicate operands over %zu CFG blocks\n",
              program->block_count);
   program->gate_stats = (struct lco_gate_stats){
      .values = mask_stats.values,
      .fills = mask_stats.fills,
      .peak_live = mask_stats.peak_live_values,
   };
   if (changed)
      *changed = mask_stats.changed_instructions;
   if (lco_flag_value(LCO_FLAG_MASK_EMIT_STATS)) {
      fprintf(stderr,
              "mask-emit: blocks=%u "
              "values=%u fills=%u "
              "peak_live=%u gated=%u dead_copies=%u%c",
              mask_stats.blocks,
              mask_stats.values, mask_stats.fills,
              mask_stats.peak_live_values,
              mask_stats.gated, mask_stats.copies_removed, 10);
   }
   return true;
}
