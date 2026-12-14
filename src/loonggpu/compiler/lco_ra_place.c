/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_ra_place.h"

#include "lco_abi.h"
#include "lco_alloc.h"
#include "lco_cfg.h"
#include "lco_liveness.h"
#include "lco_opcodes.h"
#include "lco_ra_internal.h"
#include "lco_ra_intervals.h"
#include "lco_ra_verify.h"
#include "lco_resource_ssa.h"

#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The interval arrays this file frees are allocated by lco_ra_intervals.c,
 * which goes through the accounted wrappers; releasing them with the plain
 * deallocator left a phantom live block for every convex compilation (the phi
 * OOM sweep reported exactly one 544-byte block per compile). */
#include "lco_alloc_override.h"

static bool
place_error(char *error, size_t error_size, const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return false;
}

/* Same contract as place_error(), with the offending operand in the message:
 * "alignment is not satisfied" alone does not say which instruction or which
 * register, and that is what the caller needs to decide whether the model or
 * the program is wrong. */
__attribute__((format(printf, 3, 4))) static bool
place_errorf(char *error, size_t error_size, const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(error, error_size, format, args);
      va_end(args);
   }
   return false;
}

/* An allocation failure must reach the driver as OUT_OF_MEMORY: the pass
 * wrapper only keeps a reason already stored on the program, and a plain
 * place_error would surface as UNENCODABLE (a permanent refusal). */
static bool
place_oom(struct lco_program *program, char *error, size_t error_size)
{
   if (program)
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return place_error(error, error_size, "interval allocator: out of memory");
}

/* Fragment barycentrics arrive in fixed VGPRs. If every reference to a word
 * is an interpolation read in the entry block, it is live from launch to
 * the last such read. A backedge into the entry would need it again. */
static void
bound_interpolation_inputs(const struct lco_program *program, const struct lco_cfg *cfg,
                           struct lco_ra_interval *intervals, size_t count, bool *reserved)
{
   if (program->stage != MESA_SHADER_FRAGMENT || !cfg->resolvable ||
       !cfg->block_count || cfg->pred_start[1] != cfg->pred_start[0])
      return;

   bool input[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   bool other[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         for (unsigned k = 0; k < ins->num_defs + ins->num_srcs; ++k) {
            const bool read = k >= ins->num_defs;
            const unsigned src = read ? k - ins->num_defs : 0;
            const struct lco_index word = read ? lco_instr_read_operand(ins, src) : ins->defs[k];
            if (word.kind != LCO_INDEX_FIXED || word.reg_class != LCO_REG_VGPR ||
                word.value >= ARRAY_SIZE(input))
               continue;
            if (b == 0 && read &&
                ((ins->opcode == LCO_OPCODE_V_INTERP_1_F32 && src == 0) ||
                 (ins->opcode == LCO_OPCODE_V_INTERP_2_F32 && src == 1)))
               input[word.value] = true;
            else
               other[word.value] = true;
         }
      }
   }

   for (size_t i = 0; i < count; ++i) {
      struct lco_ra_interval *span = &intervals[i];
      if (span->fixed && span->reg_class == LCO_REG_VGPR &&
          span->fixed_reg < ARRAY_SIZE(input) && input[span->fixed_reg] && !other[span->fixed_reg]) {
         span->start = 0;
         reserved[span->fixed_reg] = false;
      }
   }
}

/* Two-address ties the allocator is asked to satisfy directly.
 *
 * place_lower_two_address() materialises every tie as `D = p_copy S` before
 * allocation.  That copy is what costs the convex path one instruction per tie
 * (audit 8.13): it exists only because the allocator had no way to be told that
 * D and S may share a register, and D and S overlap at the copy by construction,
 * so a preference cannot save it either.
 *
 * A tie whose two operands are plain temporaries is therefore left in the IR
 * and recorded here instead: the allocator is asked to place D in S's register
 * (lco_ra_interval.prefer_interval), and only when it declines is the copy
 * inserted - after allocation, where the registers are known.
 */
struct place_tie {
   struct lco_block *block;
   size_t index;
   uint32_t def_temp;
   uint32_t src_temp;
   unsigned tie;
};

struct place_ties {
   struct place_tie *items;
   size_t count;
   size_t capacity;
};

static bool
place_ties_push(struct place_ties *ties, const struct place_tie *tie)
{
   if (ties->count == ties->capacity) {
      const size_t capacity = ties->capacity ? ties->capacity * 2 : 16;
      struct place_tie *grown =
         realloc(ties->items, capacity * sizeof(*grown));
      if (!grown)
         return false;
      ties->items = grown;
      ties->capacity = capacity;
   }
   ties->items[ties->count++] = *tie;
   return true;
}

static bool
place_lower_two_address(struct lco_program *program, struct place_ties *ties,
                         char *error, size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info =
            &lco_opcode_infos[instr->opcode];
         if (info->two_address_src < 0)
            continue;
         const unsigned src_index = (unsigned)info->two_address_src;
         const unsigned tied_count =
            info->def_group_size ? info->def_group_size : 1;
         if (src_index >= instr->num_srcs || instr->num_defs < tied_count)
            return place_error(error, error_size,
                                "interval allocator: malformed two-address");
         if (tied_count > instr->num_srcs - src_index)
            return place_error(error, error_size, "interval allocator: malformed two-address");
         bool needs_copy = false;
         for (unsigned lane = 0; lane < tied_count; ++lane) {
            const struct lco_index def = instr->defs[lane];
            const struct lco_index src = instr->srcs[src_index + lane];
            if (def.kind == src.kind && def.value == src.value && def.reg_class == src.reg_class)
               continue;
            if (def.kind != LCO_INDEX_TEMP || src.kind != LCO_INDEX_TEMP || def.reg_class != src.reg_class)
               return place_error(error, error_size, "interval allocator: mixed/fixed two-address operands");
            needs_copy = true;
         }
         if (!needs_copy)
            continue;
         /* A compare-exchange ties only the first word of a wider source.
          * Replacing it after placement would break the allocated tuple. */
         if (tied_count == 1 && (src_index != 0 || info->src_group_size < 2)) {
            if (!place_ties_push(ties, &(struct place_tie){
                   .block = block, .index = i, .def_temp = instr->defs[0].value,
                   .src_temp = instr->srcs[src_index].value, .tie = src_index,
                }))
               return place_oom(program, error, error_size);
            continue;
         }
         /* A tuple reads every old word before writing any destination.
          * Keep that transfer parallel when source and destination overlap. */
         const unsigned width = src_index == 0 ?
            MAX2(tied_count, info->src_group_size) : tied_count;
         if (width > instr->num_srcs - src_index)
            return place_error(error, error_size, "interval allocator: malformed tied tuple");
         enum lco_opcode opcode = lco_p_parallelcopy_for_width(width);
         if (opcode == LCO_OPCODE_COUNT)
            return place_error(error, error_size, "interval allocator: unsupported tied tuple width");
         struct lco_instr *copy = lco_instr_create(opcode);
         if (!copy)
            return place_oom(program, error, error_size);
         copy->num_defs = copy->num_srcs = width;
         copy->gate = instr->gate;
         memcpy(copy->defs, instr->defs, tied_count * sizeof(*copy->defs));
         memcpy(copy->srcs, instr->srcs + src_index, width * sizeof(*copy->srcs));
         for (unsigned lane = tied_count; lane < width; ++lane)
            copy->defs[lane] = lco_temp(program, copy->srcs[lane].reg_class);
         if (!lco_block_insert_instr_at(block, i, copy)) {
            free(copy);
            return place_oom(program, error, error_size);
         }
         for (unsigned lane = 0; lane < width; ++lane)
            instr->srcs[src_index + lane] = copy->defs[lane];
         ++i;
      }
   }
   return true;
}
static uint32_t
place_find(uint32_t *parent, uint32_t *offset, uint32_t t)
{
   if (parent[t] == t)
      return t;
   const uint32_t parent_t = parent[t];
   const uint32_t root = place_find(parent, offset, parent_t);
   offset[t] += offset[parent_t];
   parent[t] = root;
   return root;
}

static void
place_record_group(struct lco_ra_group_member *groups, uint32_t temp,
                    uint32_t root, uint32_t offset, unsigned count,
                    unsigned alignment)
{
   if (!groups)
      return;
   groups[temp].root = root;
   groups[temp].offset = offset;
   if (groups[temp].size < count)
      groups[temp].size = count;
   /* A tuple run is naturally aligned: the packer rejects a 4-wide load that
    * does not start on a 4-register boundary even when the opcode table leaves
    * def_group_alignment at 1, so the width is a floor for the alignment.
    * Only powers of two can be an alignment, so a 3-wide group keeps whatever
    * the opcode table asks for (a 3-register run cannot be "3-aligned"). */
   if ((count & (count - 1)) == 0 && alignment < count)
      alignment = count;
   if (groups[temp].alignment < alignment)
      groups[temp].alignment = alignment;
}

static bool
place_group(const struct lco_index *members, unsigned count,
             enum lco_reg_class cls, uint32_t temp_count, uint32_t *parent,
             uint32_t *offset, struct lco_ra_group_member *groups,
             unsigned alignment, const char *what, char *error,
             size_t error_size)
{
   if (count < 2 || (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR))
      return true;
   for (unsigned i = 0; i < count; ++i) {
      if (members[i].kind != LCO_INDEX_TEMP ||
          members[i].value >= temp_count || members[i].reg_class != cls)
         return true;
   }
   const uint32_t root0 = place_find(parent, offset, members[0].value);
   const uint32_t base_offset = offset[members[0].value];
   for (unsigned i = 1; i < count; ++i) {
      const uint32_t root = place_find(parent, offset, members[i].value);
      const uint32_t wanted = base_offset + i;
      if (root == root0) {
         if (offset[members[i].value] != wanted)
            return place_errorf(
               error, error_size,
               "interval allocator: inconsistent overlapping tuple groups "
               "(%s: t%u at offset %u, group wants %u)",
               what ? what : "?", members[i].value,
               offset[members[i].value], wanted);
      } else {
         parent[root] = root0;
         offset[root] = wanted - offset[members[i].value];
      }
   }
   if (lco_flag_value(LCO_FLAG_DEBUG_CONVEX_GROUPS)) {
      fprintf(stderr, "convex group %s:", what ? what : "?");
      for (unsigned i = 0; i < count; ++i)
         fprintf(stderr, " t%u@%u", members[i].value, base_offset + i);
      fprintf(stderr, "\n");
   }
   for (unsigned i = 0; i < count; ++i)
      place_record_group(groups, members[i].value, root0, base_offset + i,
                          count, alignment);
   return true;
}

bool
lco_ra_build_groups(const struct lco_program *program, const uint8_t *classes,
                    uint32_t *parent, uint32_t *offset,
                    struct lco_ra_group_member *groups, char *error,
                    size_t error_size)
{
   for (uint32_t t = 0; t < program->next_temp; ++t) {
      parent[t] = t;
      offset[t] = 0;
      groups[t] = (struct lco_ra_group_member){.root = t, .size = 1, .alignment = 1};
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         /* Grouped ties already use the destination temporaries as their
          * sources. Give the copies and the atomic the same aligned run. */
         if (info->def_group_size > 1 &&
             info->def_group_size <= instr->num_defs &&
             !place_group(instr->defs, info->def_group_size,
                           instr->defs[0].reg_class, program->next_temp,
                           parent, offset, groups,
                           lco_operand_group_alignment(program, instr, true),
                           info->name, error, error_size))
            return false;
         if (info->src_group_size > 1 &&
             info->src_group_size <= instr->num_srcs &&
             !place_group(instr->srcs, info->src_group_size,
                           instr->srcs[0].reg_class, program->next_temp,
                           parent, offset, groups,
                           lco_operand_group_alignment(program, instr, false),
                           info->name, error, error_size))
            return false;
         /* A 64-bit value lives in a VGPR pair with no src_group_size in the
          * opcode (the halves are ordinary source slots), so the pair has to be
          * unioned here by hand.  Which opcodes those are comes from the opcode
          * model - has_wide_value, derived in lco_opcodes.py from
          * WIDE_VALUE_FORMATS - not from a format list in this file: the list
          * used to live here and had drifted to four of the seven families, so
          * the second half of a 64-bit compare or wide-source form never got an
          * interval (review RA-006).  Each source pair is two sources; the mixed
          * form's trailing count is the odd source and is left alone. */
         const unsigned wide_pairs =
            info->has_wide_value ? instr->num_srcs / 2 : 0;
         for (unsigned pair = 0; pair < wide_pairs; ++pair) {
            const unsigned s = pair * 2;
            if (s + 1 >= instr->num_srcs)
               break;
            const struct lco_index a = instr->srcs[s];
            const struct lco_index b = instr->srcs[s + 1];
            if (a.kind != LCO_INDEX_TEMP || b.kind != LCO_INDEX_TEMP)
               continue;
            const struct lco_index members[2] = {a, b};
            if (!place_group(members, 2, LCO_REG_VGPR, program->next_temp,
                              parent, offset, groups, 2, info->name, error,
                              error_size))
               return false;
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const unsigned width = lco_descriptor_width(instr, s);
            if (width <= 1)
               continue;
            const struct lco_index base = instr->srcs[s];
            if (base.kind != LCO_INDEX_TEMP ||
                base.value >= program->next_temp ||
                base.value + width > program->next_temp || width > 8)
               continue;
            bool descriptor_ok = true;
            for (unsigned tail = 0; tail < width; ++tail)
               if (classes[base.value + tail] != LCO_REG_SGPR)
                  descriptor_ok = false;
            if (!descriptor_ok)
               continue;
            /* The tuple's definition already pinned the run: the temporary
             * numbers of a descriptor tuple are not required to be consecutive
             * (the streamout kernel interleaves slot2[] and control[]), so
             * "base+tail" is only a guess and must not override a real group. */
            if (groups && groups[base.value].size >= (uint32_t)width)
               continue;
            struct lco_index members[8] = {0};
            for (unsigned tail = 0; tail < width; ++tail) {
               members[tail].kind = LCO_INDEX_TEMP;
               members[tail].value = base.value + tail;
               members[tail].reg_class = LCO_REG_SGPR;
            }
            if (!place_group(members, width, LCO_REG_SGPR,
                              program->next_temp, parent, offset, groups, 1,
                              info->name, error, error_size))
               return false;
         }
      }
   }
   for (uint32_t t = 0; t < program->next_temp; ++t) {
      groups[t].root = place_find(parent, offset, t);
      groups[t].offset = offset[t];
      if (offset[t] >= program->next_temp)
         return place_error(error, error_size, "tuple offset exceeds temporary count");
      struct lco_ra_group_member *leader = &groups[groups[t].root];
      leader->size = MAX2(leader->size, offset[t] + 1);
      leader->alignment = MAX2(leader->alignment, groups[t].alignment);
   }
   return true;
}
/* Diagnose invalid physical register numbers before constructing intervals. */
static bool
place_check_fixed_bounds(struct lco_program *program, char *error,
                          size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind != LCO_INDEX_FIXED)
               continue;
            const char *name = NULL;
            uint32_t limit = 0;
            switch (index.reg_class) {
            case LCO_REG_SGPR:
               name = "SGPR";
               limit = LCO_ABI_ORDINARY_SGPR_COUNT;
               break;
            case LCO_REG_LANE_MASK:
               /* p0-p3 are predicate selectors in the scalar encoding space,
                * not ordinary SGPR allocation slots. */
               if (index.value >= LCO_PREDICATE_BASE &&
                   index.value < LCO_PREDICATE_END)
                  continue;
               name = "lane mask";
               limit = LCO_ABI_ORDINARY_SGPR_COUNT;
               break;
            case LCO_REG_VGPR:
               name = "VGPR";
               limit = lco_vgpr_limit(program);
               break;
            default:
               continue;
            }
            if (index.value >= limit) {
               program->failure = LCO_FAILURE_INVALID_IR;
               return place_errorf(
                  error, error_size,
                  "fixed %s register %u exceeds the LG200 register file", name,
                  index.value);
            }
            if (index.reg_class == LCO_REG_SGPR && d >= instr->num_defs &&
                lco_descriptor_width(instr, d - instr->num_defs) > limit - index.value) {
               program->failure = LCO_FAILURE_INVALID_IR;
               return place_errorf(error, error_size,
                                    "fixed descriptor at s%u exceeds the SGPR file",
                                    index.value);
            }
         }
      }
   }
   return true;
}


static bool
place_classes(const struct lco_program *program, uint8_t *classes,
               const struct place_ties *ties, char *error, size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->two_address_src >= 0) {
            const unsigned src_index = (unsigned)info->two_address_src;
            const struct lco_index def = instr->defs[0];
            const struct lco_index src = instr->srcs[src_index];
            /* A recorded tie is materialised after allocation: the instruction
             * may still read its operand here, and the allocator is asked to put
             * the destination in that operand's register. */
            bool pending = false;
            for (size_t t = 0; ties && t < ties->count; ++t)
               if (ties->items[t].block == block && ties->items[t].index == i)
                  pending = true;
            /* A pending tie is materialised after allocation, so its copy is
             * not there to validate yet - but the instruction's operands still
             * need a register class.  Skipping the whole instruction left every
             * operand of a pending tie unclassified, the interval builder then
             * dropped them (class unknown), and the writeback failed with "a
             * temporary had no interval" on shapes as ordinary as an 8x8 mac
             * block (WORKLOG 2026-11-07, pressure_block). */
            if (!pending &&
                (src_index >= instr->num_srcs || instr->num_defs == 0 ||
                 def.kind != src.kind || def.value != src.value ||
                 def.reg_class != src.reg_class))
               return place_error(
                  error, error_size,
                  "interval allocator: two-address lowering left a mismatch");
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const unsigned width = lco_descriptor_width(instr, s);
            if (width <= 1)
               continue;
            const struct lco_index base = instr->srcs[s];
            if (base.kind != LCO_INDEX_TEMP ||
                base.value >= program->next_temp ||
                base.value + width > program->next_temp)
               continue;
            bool compatible = true;
            for (unsigned tail = 0; tail < width; ++tail)
               if (classes[base.value + tail] != LCO_REG_CLASS_COUNT &&
                   classes[base.value + tail] != LCO_REG_SGPR)
                  compatible = false;
            if (!compatible)
               continue;
            for (unsigned tail = 0; tail < width; ++tail)
               classes[base.value + tail] = LCO_REG_SGPR;
         }
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            const struct lco_index index =
               d < instr->num_defs ? instr->defs[d]
                                   : instr->srcs[d - instr->num_defs];
            if (index.kind != LCO_INDEX_TEMP || index.value >= program->next_temp)
               continue;
            if (index.reg_class != LCO_REG_VGPR &&
                index.reg_class != LCO_REG_SGPR &&
                index.reg_class != LCO_REG_LANE_MASK && index.reg_class != LCO_REG_SCC)
               return place_error(
                  error, error_size,
                  "interval allocator: unsupported register class");
            if (classes[index.value] == LCO_REG_CLASS_COUNT)
               classes[index.value] = (uint8_t)index.reg_class;
            else if (classes[index.value] != (uint8_t)index.reg_class)
               return place_error(
                  error, error_size,
                  "interval allocator: a temporary changes register class");
         }
      }
   }
   return true;
}

/* True when the temporaries never hold a value at the same time: a tuple can
 * then ask them to share one register (coalescing).  A wrapping (loop-carried)
 * range or a missing one is never disjoint. */
static bool
place_ranges_disjoint(const struct lco_live_ranges *ranges, uint32_t a,
                       uint32_t b)
{
   if (!ranges || a >= ranges->temp_count || b >= ranges->temp_count ||
       !ranges->count[a] || !ranges->count[b])
      return false;
   uint32_t start[2] = {UINT32_MAX, UINT32_MAX}, end[2] = {0, 0};
   const uint32_t temp[2] = {a, b};
   for (unsigned k = 0; k < 2; ++k) {
      for (uint32_t r = 0; r < ranges->count[temp[k]]; ++r) {
         const struct lco_live_range *range =
            &ranges->ranges[ranges->start[temp[k]] + r];
         if (range->wraps || range->def_block == UINT32_MAX)
            return false;
         const uint32_t range_start =
            (range->start_block << 16) | range->start_instr;
         const uint32_t range_end = (range->end_block << 16) | range->end_instr;
         if (range_start < start[k])
            start[k] = range_start;
         if (range_end > end[k])
            end[k] = range_end;
      }
   }
   return end[0] <= start[1] || end[1] <= start[0];
}

static void
place_note_refusal(const char *reason)
{
   if (lco_flag_bool(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "lco: convex allocation refused: %s\n",
              reason ? reason : "no reason recorded");
}

/* Optional range diagnostics use the intervals from before tie insertion.
 * Physical word replay runs independently for every assignment. */
static bool
place_replay_interference(struct lco_program *program,
                           const struct lco_live_ranges *ranges,
                           uint32_t *reg_of_temp, uint32_t temp_count,
                           char *error, size_t error_size)
{
   const char *verify_mode = lco_flag_value(LCO_FLAG_RA_VERIFY);
   if (!verify_mode || !*verify_mode || !strcmp(verify_mode, "values"))
      return true;
   const bool strict = strtoul(verify_mode, NULL, 10) >= 2;
   unsigned violations = 0;
   program->failure = lco_ra_verify_interference(program, ranges, reg_of_temp, temp_count,
                                                 strict, &violations, error, error_size);
   if (program->failure != LCO_FAILURE_NONE)
      return false;
   if (violations && !strict)
      fprintf(stderr, "convex ra verify: %u overlapping pair(s) accepted\n",
              violations);
   return true;
}

/* Use the same legality and cost calculation as scalar demotion and memory
 * spilling. The placement supplies the blocking homes and the request width. */
static bool
select_gate_split(const struct lco_program *program, const struct lco_cfg *cfg,
                  const struct lco_ra_interval *ranges, size_t count, size_t request,
                  const struct lco_ra_interval_assignment *homes, struct lco_spill_selection *out)
{
   uint32_t *cost = calloc(program->next_temp, sizeof(*cost));
   if (!cost)
      return false;
   /* A split rewrites every gate read, including reads before the refusal. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_index gate = block->instructions[i]->gate;
         if (gate.kind == LCO_INDEX_TEMP)
            cost[gate.value] = lco_spill_charge_transfer(cost[gate.value], cfg, b);
      }
   }
   struct gate_choice { uint32_t temp, span, cost, end; };
   struct gate_choice *best = calloc(count, sizeof(*best));
   if (!best) {
      free(cost);
      return false;
   }
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_interval *r = &ranges[i];
      if (!homes[i].split_group || r->fixed || !r->predicate_resident ||
          r->end - r->start <= 1 || !cost[r->id])
         continue;
      uint32_t span = 0;
      for (size_t j = 0; j < r->segment_count; ++j)
         span += r->segments[j].last - r->segments[j].first + 1;
      struct gate_choice *choice = &best[homes[i].split_group - 1];
      if (!choice->cost || lco_spill_score_better(span, cost[r->id], r->end,
                                                  choice->span, choice->cost, choice->end))
         *choice = (struct gate_choice){r->id, span, cost[r->id], r->end};
   }
   free(cost);
   if (!best[request].cost) {
      free(best);
      return true;
   }
   unsigned groups = 0;
   for (size_t i = 0; i < count; ++i)
      groups += best[i].cost != 0;
   out->items = calloc(groups, sizeof(*out->items));
   if (!out->items) {
      free(best);
      return false;
   }
   for (size_t i = 0; i < count; ++i)
      if (best[i].cost)
         out->items[out->count++].temp = best[i].temp;
   free(best);
   return true;
}

static bool
select_vector_spills(struct lco_program *program, struct lco_cfg *cfg, const struct lco_liveness *live,
                     const struct lco_live_ranges *ranges, unsigned round,
                     struct lco_spill_selection *selection)
{
   const struct lco_ra_demand *demand = &program->ra.demand;
   if (!program->ra.conflicts.count)
      return true;
   const unsigned watermark = program->spill_prologue.watermark ?
      program->spill_prologue.watermark : program->next_temp;
   unsigned need = demand->request_width > demand->free_slots ?
                   demand->request_width - demand->free_slots : demand->request_width;
   for (unsigned r = 0; r < round && need < 64; ++r)
      need *= 2;
   unsigned target = demand->available;
   if (program->stage == MESA_SHADER_COMPUTE) {
      /* Include the address and reload temporaries in the same demand as
       * the blocking tuple. One batch can cover later pressure peaks. */
      target -= MIN2(target, 24u);
      unsigned peak = 0;
      if (!lco_ir_spill_class_pressure(program, ranges, LCO_REG_VGPR, &peak, NULL, NULL))
         return false;
      if (peak > target)
         need = MAX2(need, peak - target + demand->request_width);
   }
   uint8_t *dockable = lco_ir_spill_dockable_set(program, LCO_REG_VGPR, watermark,
                                                 cfg, ranges, NULL, NULL, 0);
   bool ok = dockable && lco_ir_spill_select(program, cfg, live, ranges, LCO_REG_VGPR,
                                             target, need, watermark,
                                             demand->pressure_block, demand->pressure_instr,
                                             NULL, 0, dockable, NULL, selection);
   free(dockable);
   return ok;
}

bool
lco_ra_park_vector_victims(struct lco_program *program,
                           const struct lco_spill_selection *victims,
                           unsigned local_size, struct lco_ra_spill_round *round_out,
                           char *error, size_t error_size)
{
   if (round_out)
      memset(round_out, 0, sizeof(*round_out));
   if (!program || !victims || !victims->count) {
      if (error && error_size)
         snprintf(error, error_size,
                  "interval spill: no victims to park");
      return false;
   }
   /* The carrier takes temp numbers, not intervals: the interval index is the
    * allocator's own view and means nothing after the rewrite. */
   uint32_t *temps = malloc(victims->count * sizeof(*temps));
   if (!temps) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "interval spill: out of memory");
      return false;
   }
   for (unsigned i = 0; i < victims->count; ++i)
      temps[i] = victims->items[i].temp;
   struct lco_ir_spill_park_result result = {0};
   bool changed = false;
   /* Zero scratch offset keeps the vertex stage on the LDS-only path: the RA
    * does not own the staged scratch window (the caller's compile options do),
    * and a carrier that refuses is a structured failure, not a silent spill. */
   const bool parked =
      lco_ir_spill_program_victims(program, LCO_REG_VGPR, temps, victims->count,
                                   local_size, 0, &result, &changed, error,
                                   error_size);
   free(temps);
   if (round_out) {
      round_out->parked = result.parked;
      round_out->skipped = result.skipped;
      round_out->slots = result.slots;
      round_out->changed = changed;
   }
   /* "Parked nothing" and "refused" are the same answer for the fixpoint: this
    * round bought no registers, so the caller must not retry forever. */
   return parked && result.parked > 0;
}

/* A group that was skipped during placement still imposes the instruction's
 * alignment on its rewritten operands.  Catch it here instead of letting the
 * packer reject an unencodable pair later.  Kept out of the allocator body so
 * the function stays inside the cleanliness ratchet. */
static bool
place_check_tuple_alignment(const struct lco_program *program, char *error,
                             size_t error_size)
{
   /* A group that was skipped above still imposes the instruction's
   * alignment on its rewritten operands.  Catch it here instead of letting
   * the packer reject an unencodable pair later. */
   for (size_t b = 0; b < program->block_count; ++b) {
     const struct lco_block *block = program->blocks[b];
     for (size_t i = 0; i < block->instruction_count; ++i) {
        const struct lco_instr *instr = block->instructions[i];
        const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
        if (info->def_group_size > 1 &&
            info->def_group_alignment > 1 &&
            instr->num_defs > 0 && instr->defs[0].kind == LCO_INDEX_FIXED &&
            (instr->defs[0].value % info->def_group_alignment) != 0)
           return place_errorf(
              error, error_size,
              "interval allocator: tuple definition alignment is not "
              "satisfied (%s def r%u, alignment %u)",
              info->name, instr->defs[0].value,
              info->def_group_alignment);
        if (info->src_group_size > 1 && info->src_group_alignment > 1 &&
            instr->num_srcs > 0 && instr->srcs[0].kind == LCO_INDEX_FIXED &&
            (instr->srcs[0].value % info->src_group_alignment) != 0)
           return place_errorf(
              error, error_size,
              "interval allocator: tuple source alignment is not satisfied "
              "(%s src r%u, alignment %u)",
              info->name, instr->srcs[0].value,
              info->src_group_alignment);
     }
   }
   return true;
}

static bool
place_apply_assignments(struct lco_program *program,
                         const uint32_t *reg_of_temp, uint32_t temp_count, unsigned *sgprs,
                         unsigned *vgprs)
{
   unsigned max_sgpr = 0, max_vgpr = 0;
   bool missing = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (instr->gate.kind == LCO_INDEX_TEMP) {
            uint32_t temp = instr->gate.value;
            if (temp >= temp_count || reg_of_temp[temp] < LCO_PREDICATE_BASE ||
                reg_of_temp[temp] >= LCO_PREDICATE_END) {
               missing = true;
            } else {
               instr->gate.kind = LCO_INDEX_FIXED;
               instr->gate.value = reg_of_temp[temp];
            }
         }
         const int sio = lco_sio_descriptor_vgpr(instr);
         if (sio >= 0)
            max_vgpr = MAX2(max_vgpr, (unsigned)sio + 1);
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            struct lco_index *index =
               d < instr->num_defs ? &instr->defs[d]
                                   : &instr->srcs[d - instr->num_defs];
            if (index->kind == LCO_INDEX_TEMP) {
               if (index->value >= temp_count ||
                   reg_of_temp[index->value] == UINT32_MAX) {
                  missing = true;
                  continue;
               }
               const uint32_t reg = reg_of_temp[index->value];
               index->kind = LCO_INDEX_FIXED;
               index->value = reg;
            }
            if (index->kind != LCO_INDEX_FIXED)
               continue;

            /* A compare result in s0..s101 occupies the same storage as an
             * integer. Dedicated predicates and SCC have their own storage. */
            switch (lco_storage_class(*index)) {
            case LCO_REG_SGPR: {
               const unsigned width = d < instr->num_defs ? 1 :
                  MAX2(1, lco_descriptor_width(instr, d - instr->num_defs));
               max_sgpr = MAX2(max_sgpr, index->value + width);
               break;
            }
            case LCO_REG_VGPR:
               max_vgpr = MAX2(max_vgpr, index->value + 1);
               break;
            default:
               break;
            }
         }
      }
   }
   *sgprs = max_sgpr;
   *vgprs = max_vgpr;
   return !missing;
}

static bool
constrain_virtual_gates(const struct lco_program *program, struct lco_ra_interval *intervals,
                        size_t interval_count, uint32_t *by_temp, char *error, size_t error_size)
{
   if (!lco_program_has_virtual_gates(program))
      return true;
   /* A virtual gate is a required predicate use of the same temporary as
    * its definition and data reads. Its producer and other uses must all
    * accept that file. Gates requiring a transfer reach placement as fills. */
   for (uint32_t t = 0; t < program->next_temp; ++t)
      by_temp[t] = UINT32_MAX;
   for (size_t i = 0; i < interval_count; ++i)
      if (intervals[i].can_use_predicate)
         by_temp[intervals[i].id] = i;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         struct lco_index gate = ins->gate;
         if (gate.kind != LCO_INDEX_TEMP)
            continue;
         if (!lco_instr_accepts_gate(ins) || gate.reg_class != LCO_REG_LANE_MASK ||
             gate.modifiers || gate.value >= program->next_temp || by_temp[gate.value] == UINT32_MAX) {
            return place_errorf(error, error_size, "gate t%u at block %zu instruction %zu requires a predicate transfer",
                                 gate.value, b, i);
         }
         struct lco_ra_interval *r = &intervals[by_temp[gate.value]];
         r->predicate_resident = true;
         r->can_use_predicate = false;
      }
   }
   return true;
}

/* A required gate occupies a predicate only on paths carrying its
 * definition. Derive the per-block span from all reads, including PJ2,
 * and the CFG boundary sets. Empty blocks carry no instruction phases. */
static bool
segment_gates_and_conditions(const struct lco_program *program, const struct lco_liveness *live,
                       struct lco_ra_interval *intervals,
                       size_t count, uint32_t *by_temp, struct lco_ra_segment **storage)
{
   size_t gates = 0;
   for (size_t i = 0; i < count; ++i)
      if (!intervals[i].fixed && (intervals[i].predicate_resident || intervals[i].reg_class == LCO_REG_SCC))
         ++gates;
   if (!gates)
      return true;
   const size_t blocks = program->block_count;
   struct lco_ra_segment *parts = calloc(gates, blocks * sizeof(*parts));
   if (!parts)
      return false;
   *storage = parts;
   for (uint32_t t = 0; t < program->next_temp; ++t)
      by_temp[t] = UINT32_MAX;
   for (size_t i = 0; i < count; ++i) {
      struct lco_ra_interval *r = &intervals[i];
      if (r->fixed || (!r->predicate_resident && r->reg_class != LCO_REG_SCC))
         continue;
      by_temp[r->id] = i;
      size_t base = 0;
      for (size_t b = 0; b < blocks; ++b) {
         const size_t n = program->blocks[b]->instruction_count;
         parts[b].first = n && lco_liveness_live_in(live, b, r->id) ? base : SIZE_MAX;
         parts[b].last = n && lco_liveness_live_out(live, b, r->id) ? base + 2 * n - 1 : 0;
         base += 2 * n;
      }
      r->segments = parts;
      parts += blocks;
   }
   size_t phase = 0;
   for (size_t b = 0; b < blocks; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i, phase += 2) {
         const struct lco_instr *ins = block->instructions[i];
         for (unsigned j = 0; j <= ins->num_srcs + ins->num_defs; ++j) {
            bool write = j < ins->num_defs;
            struct lco_index op = write ? ins->defs[j] : j == ins->num_srcs + ins->num_defs
                                      ? ins->gate : ins->srcs[j - ins->num_defs];
            if (op.kind != LCO_INDEX_TEMP || op.value >= program->next_temp || by_temp[op.value] == UINT32_MAX)
               continue;
            struct lco_ra_segment *span = (struct lco_ra_segment *)intervals[by_temp[op.value]].segments + b;
            span->first = MIN2(span->first, phase + write);
            span->last = MAX2(span->last, phase + write);
         }
      }
   }
   for (size_t i = 0; i < count; ++i) {
      struct lco_ra_interval *r = &intervals[i];
      if (r->fixed || (!r->predicate_resident && r->reg_class != LCO_REG_SCC))
         continue;
      struct lco_ra_segment *span = (struct lco_ra_segment *)r->segments;
      r->segment_count = 0;
      for (size_t b = 0; b < blocks; ++b)
         if (span[b].first != SIZE_MAX)
            span[r->segment_count++] = span[b];
      assert(r->segment_count);
      r->start = span[0].first;
      r->end = span[r->segment_count - 1].last;
   }
   return true;
}

bool
lco_ra_place_intervals(struct lco_program *program, unsigned *num_sgprs,
                            unsigned *num_vgprs, char *error,
                            size_t error_size)
{
   return lco_ra_plan_intervals(program, num_sgprs, num_vgprs, 0, NULL, error, error_size);
}

/* A spill edits virtual operands. Expand each conflicting tuple home to the
 * temporaries grouped into it, in the order used by spill membership queries. */
static bool
record_conflicting_temps(struct lco_program *program, const struct lco_ra_interval *intervals,
                         const struct lco_ra_interval_assignment *homes, size_t count,
                         uint32_t *parent, uint32_t *offset, uint8_t *blocked)
{
   const uint32_t temps = program->next_temp;
   memset(blocked, 0, temps);
   for (size_t i = 0; i < count; ++i) {
      if (homes[i].conflicts && intervals[i].id < temps)
         blocked[place_find(parent, offset, intervals[i].id)] = true;
   }
   unsigned members = 0;
   for (uint32_t t = 0; t < temps; ++t)
      members += blocked[place_find(parent, offset, t)];
   if (members) {
      program->ra.conflicts.temps = malloc(members * sizeof(*program->ra.conflicts.temps));
      if (!program->ra.conflicts.temps)
         return false;
      for (uint32_t t = 0; t < temps; ++t)
         if (blocked[parent[t]])
            program->ra.conflicts.temps[program->ra.conflicts.count++] = t;
   }
   program->ra.conflicts.words = program->ra.demand.live;
   program->ra.conflicts.file = program->ra.demand.reg_class;
   program->ra.conflicts.valid = true;
   return true;
}

bool
lco_ra_plan_intervals(struct lco_program *program,
                                 unsigned *num_sgprs, unsigned *num_vgprs,
                                 unsigned spill_round,
                                 struct lco_ra_split_plan *plan,
                                 char *error, size_t error_size)
{
   if (!program || !num_sgprs || !num_vgprs)
      return place_error(error, error_size, "interval allocator: bad arguments");
   lco_ra_state_finish(&program->ra);
   program->failure = LCO_FAILURE_NONE;
   if (!lco_validate_instruction_bounds(program, error, error_size)) {
      program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   if (!place_check_fixed_bounds(program, error, error_size))
      return false;
   const size_t live_entry = lco_alloc_live_blocks();
   const size_t serial_entry = lco_alloc_serial();
   struct place_ties ties = {0};
   if (!place_lower_two_address(program, &ties, error, error_size)) {
      free(ties.items);
      return false;
   }
   const uint32_t temp_count = program->next_temp;
   uint8_t *classes = calloc(temp_count ? temp_count : 1, sizeof(*classes));
   uint32_t *parent = malloc((temp_count ? temp_count : 1) * sizeof(*parent));
   uint32_t *offset = calloc(temp_count ? temp_count : 1, sizeof(*offset));
   if (!classes || !parent || !offset) {
      free(ties.items);
      free(offset);
      free(parent);
      free(classes);
      return place_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      classes[t] = LCO_REG_CLASS_COUNT;
   }

   struct lco_ra_group_member *groups =
      calloc(temp_count ? temp_count : 1, sizeof(*groups));
   if (!groups) {
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return place_oom(program, error, error_size);
   }
   if (!place_classes(program, classes, &ties, error, error_size) ||
       !lco_ra_build_groups(program, classes, parent, offset, groups, error,
                             error_size)) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return false;
   }
   /* The ranges are needed twice: the group validation below asks whether two
    * temporaries a tuple wants in one register are ever live at the same time,
    * and the interval view consumes them once the groups are final. */
   /* The ranges treat a failed CFG build as "not resolvable" and still return
    * true; this allocator needs the loop/phi edges, so a build failure here is an
    * allocation failure and an unresolvable CFG is a shape it must refuse. */
   struct lco_cfg cfg;
   struct lco_liveness live;
   struct lco_live_ranges ranges;
   if (!lco_cfg_build(program, &cfg)) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return place_error(error, error_size,
                          "interval allocator: out of memory");
   }
   const bool cfg_resolvable = cfg.resolvable;
   if (!cfg_resolvable) {
      lco_cfg_finish(&cfg);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = LCO_FAILURE_UNSUPPORTED;
      return place_error(error, error_size,
                          "interval allocator: the CFG is not resolvable");
   }
   /* The ranges are a query on the CFG and the bitset solution, not a fourth
    * place that rebuilds them (WP-12's contract, RA-011): this allocator used to
    * decode the CFG here, throw it away, and let lco_live_ranges_build decode it
    * again and build the bitsets too.  Building both once and handing them to
    * lco_live_ranges_build_with saves a full decode per allocation. */
   if (!lco_liveness_build_with_cfg(program, &cfg, &live)) {
      lco_cfg_finish(&cfg);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return place_error(error, error_size, "interval allocator: out of memory");
   }
   if (!lco_live_ranges_build_with(program, &ranges, &cfg, &live)) {
      lco_liveness_finish(&live);
      lco_cfg_finish(&cfg);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return place_error(error, error_size,
                          "interval allocator: cannot build live ranges");
   }
   /* The CFG was resolvable a moment ago, so a now-unresolvable range view
    * means the rebuild inside lco_live_ranges_build failed to allocate (it
    * treats that as "not resolvable" and still returns true).  Without this
    * check the allocator proceeds without the loop/phi edges and can emit an
    * unencodable assignment. */
   if (program->next_temp && !ranges.resolvable) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      lco_liveness_finish(&live);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return place_error(error, error_size,
                          "interval allocator: out of memory");
   }
   if (temp_count) {
      uint32_t *members = calloc(temp_count, sizeof(*members));
      uint32_t *max_offset = calloc(temp_count, sizeof(*max_offset));
      uint32_t *group_align = calloc(temp_count, sizeof(*group_align));
      uint32_t *slot_gen = calloc(temp_count, sizeof(*slot_gen));
      uint32_t *slot_head = calloc(temp_count, sizeof(*slot_head));
      uint32_t *next_in_slot = calloc(temp_count, sizeof(*next_in_slot));
      uint32_t *member_head = calloc(temp_count, sizeof(*member_head));
      uint32_t *member_next = calloc(temp_count, sizeof(*member_next));
      if (!members || !max_offset || !group_align || !slot_gen || !slot_head ||
          !next_in_slot || !member_head || !member_next) {
         free(member_next);
         free(member_head);
         free(members);
         free(max_offset);
         free(group_align);
         free(slot_gen);
         free(slot_head);
         free(next_in_slot);
         lco_liveness_finish(&live);
         lco_live_ranges_finish(&ranges);
         lco_cfg_finish(&cfg);
         free(groups);
         free(offset);
         free(parent);
         free(classes);
         free(ties.items);
         return place_oom(program, error, error_size);
      }
      bool conflict = false, count_conflict = false;
      uint32_t conflict_temp = 0, conflict_root = 0, conflict_slot = 0;
      uint32_t conflict_owner = 0;
      /* Members bucketed per root: the solve used to rescan every temporary
       * once per group, which is quadratic on a spilled program (measured as
       * the whole cost of the second allocation).  Ascending order per bucket
       * keeps the walk identical to the scan it replaces. */
      for (uint32_t t = 0; t < temp_count; ++t)
         member_head[t] = UINT32_MAX;
      for (uint32_t t = temp_count; t-- > 0;) {
         const uint32_t r = groups[t].root;
         member_next[t] = member_head[r];
         member_head[r] = t;
      }
      for (uint32_t root = 0, generation = 0;
           root < temp_count && !conflict; ++root) {
         if (groups[root].root != root)
            continue;
         ++generation;
         uint32_t slots = 0, max_slot = 0;
         for (uint32_t t = member_head[root]; t != UINT32_MAX && !conflict;
              t = member_next[t]) {
            const uint32_t slot = groups[t].offset;
            if (slot >= temp_count) {
               conflict = true;
               conflict_temp = t;
               conflict_root = root;
               conflict_slot = slot;
               conflict_owner = t;
               break;
            }
            if (slot_gen[slot] == generation) {
               /* Two temporaries want one register.  That is legal when they
                * are never live at the same time: they coalesce into one
                * register instead of failing the shader.  Every temporary
                * already in the slot has to be disjoint, not just the first
                * one, or two overlapping values would ride one register. */
               bool disjoint = true;
               uint32_t owner = UINT32_MAX;
               for (uint32_t other = slot_head[slot]; other != UINT32_MAX;
                    other = next_in_slot[other]) {
                  if (!place_ranges_disjoint(&ranges, other, t)) {
                     disjoint = false;
                     owner = other;
                     break;
                  }
               }
               if (!disjoint) {
                  conflict = true;
                  conflict_temp = t;
                  conflict_root = root;
                  conflict_slot = slot;
                  conflict_owner = owner;
                  break;
               }
               next_in_slot[t] = slot_head[slot];
               slot_head[slot] = t;
               if (groups[t].alignment > group_align[root])
                  group_align[root] = groups[t].alignment;
               continue;
            }
            slot_gen[slot] = generation;
            slot_head[slot] = t;
            next_in_slot[t] = UINT32_MAX;
            ++slots;
            if (slot > max_slot)
               max_slot = slot;
            if (groups[t].alignment > group_align[root])
               group_align[root] = groups[t].alignment;
         }
         if (!conflict && slots != max_slot + 1) {
            conflict = true;
            count_conflict = true;
            conflict_root = root;
            conflict_temp = root;
            conflict_slot = max_slot;
            conflict_owner = slots;
         }
         if (!conflict) {
            groups[root].size = max_slot + 1;
            groups[root].alignment = group_align[root] ? group_align[root] : 1;
         }
      }
      free(member_next);
      free(member_head);
      free(members);
      free(max_offset);
      free(group_align);
      free(slot_gen);
      free(slot_head);
      free(next_in_slot);
      if (conflict) {
         lco_liveness_finish(&live);
         lco_live_ranges_finish(&ranges);
         lco_cfg_finish(&cfg);
         free(groups);
         free(offset);
         free(parent);
         free(classes);
         free(ties.items);
         if (count_conflict)
            return place_errorf(
               error, error_size,
               "interval allocator: overlapping tuple groups (root t%u has %u "
               "distinct slots but its run ends at offset %u)",
               conflict_root, conflict_owner, conflict_slot);
         return place_errorf(
            error, error_size,
            "interval allocator: overlapping tuple groups (t%u wants offset %u "
            "of root t%u, already held by t%u - the two groups require these "
            "temporaries in one register, which needs coalescing)",
            conflict_temp, conflict_slot, conflict_root, conflict_owner);
      }
   }

   uint32_t *pin_end = lco_live_range_pin_ends(program, &ranges);
   if (temp_count && !pin_end) {
      lco_liveness_finish(&live);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return place_oom(program, error, error_size);
   }

   struct lco_ra_interval *intervals = NULL;
   size_t interval_count = 0;
   const size_t live_before = lco_alloc_live_blocks();
   const size_t failures_before_intervals = lco_alloc_failure_count();
   if (!lco_ra_intervals_from_ranges_convex(program, classes, &ranges, pin_end,
                                            groups, &intervals,
                                            &interval_count)) {
      /* The builder returns false both for an allocation failure and for a
       * group/interval it cannot represent.  The accounted allocator counts
       * the former, so the two get different structured reasons. */
      const bool oom =
         lco_alloc_failure_count() != failures_before_intervals;
      lco_liveness_finish(&live);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(groups);
      free(pin_end);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY
                             : LCO_FAILURE_UNSUPPORTED;
      return place_error(error, error_size,
                          oom ? "interval allocator: out of memory"
                              : "interval allocator: cannot build intervals");
   }
   if (!constrain_virtual_gates(program, intervals, interval_count, pin_end, error, error_size)) {
      lco_liveness_finish(&live);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(intervals);
      free(groups);
      free(pin_end);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   struct lco_ra_segment *resource_segments = NULL;
   if (!segment_gates_and_conditions(program, &live, intervals, interval_count, pin_end, &resource_segments)) {
      lco_liveness_finish(&live);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(intervals);
      free(groups);
      free(pin_end);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return place_oom(program, error, error_size);
   }
   if (lco_flag_value(LCO_FLAG_DEBUG_CONVEX_GROUPS))
      fprintf(stderr,
              "convex intervals: live %zu -> %zu (temp_count %u, intervals %u)\n",
              live_before, lco_alloc_live_blocks(), temp_count,
              (unsigned)interval_count);
   free(groups);
   free(pin_end);

   /* Ask for the tie before the allocation, not after: a destination that lands
    * in its operand's register makes the copy unnecessary, and the copy is the
    * one instruction the convex path spends per tie.  The intervals are one per
    * temporary, so the pair is a lookup by id. */
   for (size_t t = 0; t < ties.count; ++t) {
      size_t def_index = SIZE_MAX, src_index = SIZE_MAX;
      for (size_t i = 0; i < interval_count; ++i) {
         if (intervals[i].fixed)
            continue;
         if (intervals[i].id == ties.items[t].def_temp)
            def_index = i;
         if (intervals[i].id == ties.items[t].src_temp)
            src_index = i;
      }
      if (def_index == SIZE_MAX || src_index == SIZE_MAX)
         continue;
      /* Only an operand whose final read is this instruction may share the
       * destination. A later use, including one reached through a loop back
       * edge, must keep the original value alive after the tied write. */
      if (intervals[src_index].end == intervals[def_index].start + 1 &&
          intervals[def_index].start > 0)
         intervals[src_index].end = intervals[def_index].start - 1;
      if (intervals[def_index].start > intervals[src_index].end) {
         intervals[def_index].has_prefer_interval = true;
         intervals[def_index].prefer_interval = (uint32_t)src_index;
         intervals[def_index].prefer_offset = 0;
      }
   }

   bool reserved_sgpr[LCO_ABI_ORDINARY_SGPR_COUNT] = {0};
   bool reserved_vgpr[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   lco_ra_mark_fixed_registers(program, reserved_sgpr, reserved_vgpr);
   bound_interpolation_inputs(program, &cfg, intervals, interval_count, reserved_vgpr);
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT];
   lco_ra_init_interval_pools(program, reserved_sgpr, reserved_vgpr, pools);
   if (lco_flag_value(LCO_FLAG_DEBUG_CONVEX_GROUPS)) {
      for (size_t i = 0; i < interval_count; ++i)
         if (intervals[i].size > 1)
            fprintf(stderr, "convex interval t%u size %u align %u start %u\n",
                    intervals[i].id, intervals[i].size,
                    intervals[i].alignment, intervals[i].start);
   }
   struct lco_ra_interval_assignment *assignments =
      calloc(interval_count ? interval_count : 1, sizeof(*assignments));
   struct lco_ra_interval_failure failure = {0};
   if (!assignments || !lco_ra_allocate_intervals(intervals, interval_count,
                                                  pools, assignments, &failure)) {
      /* The caller branches on program->failure; without this the pass
       * wrapper reports the interval failure as INVALID_IR (permanent).
       * Exhaustion keeps its class so the pressure retry and the driver's
       * OOM/exhaustion split still work for the convex path. */
      if (!assignments) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      } else if (failure.valid) {
         const struct lco_ra_interval *interval =
            failure.interval < interval_count ? &intervals[failure.interval]
                                              : NULL;
         switch (interval ? lco_ra_interval_file(interval) : LCO_REG_CLASS_COUNT) {
         case LCO_REG_VGPR:
            program->failure = LCO_FAILURE_VGPR_EXHAUSTED;
            break;
         case LCO_REG_SGPR:
            program->failure = LCO_FAILURE_SGPR_EXHAUSTED;
            break;
         case LCO_REG_SCC:
            program->failure = LCO_FAILURE_SCC_EXHAUSTED;
            break;
         case LCO_REG_LANE_MASK:
            program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
            break;
         default:
            break;
         }
         if (interval) {
            program->ra.conflicts.request_temp = interval->id;
            program->ra.demand.valid = true;
            program->ra.demand.reg_class = lco_ra_interval_file(interval);
            uint32_t pos = interval->start / 2;
            for (size_t b = 0; b < program->block_count; ++b) {
               size_t count = program->blocks[b]->instruction_count;
               if (pos < count) {
                  program->ra.demand.pressure_block = b;
                  program->ra.demand.pressure_instr = pos;
                  break;
               }
               pos -= count;
            }
            const struct lco_ra_pool *pool = &pools[program->ra.demand.reg_class];
            const uint32_t capacity = pool->limit - pool->base;
            program->ra.demand.request_width = failure.required;
            program->ra.demand.available = capacity;
            program->ra.demand.required = capacity - failure.available + failure.required;
            program->ra.demand.live = failure.live_words;
            program->ra.demand.free_slots = failure.available;
            program->ra.demand.largest_run = failure.largest_run;
            program->ra.demand.fragmented = lco_ra_failure_is_fragmented(&failure);
         }
      } else if (failure.invalid_home) {
         program->failure = LCO_FAILURE_INVALID_IR;
      } else if (failure.out_of_memory) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      }
      if (error && error_size) {
         if (failure.valid) {
            const char *class_name = "unknown";
            if (failure.interval < interval_count) {
               switch (lco_ra_interval_file(&intervals[failure.interval])) {
               case LCO_REG_VGPR: class_name = "VGPR"; break;
               case LCO_REG_SGPR: class_name = "SGPR"; break;
               case LCO_REG_SCC: class_name = "SCC"; break;
               case LCO_REG_LANE_MASK: class_name = "lane-mask"; break;
               default: break;
               }
            }
            /* Preserve the register-file exhaustion diagnostic for driver callers. */
            snprintf(error, error_size,
                     "interval allocator: %s register file exhausted "
                     "(%u registers needed, alignment %u, %u available, "
                     "largest aligned run %u%s)",
                     class_name, failure.required, failure.alignment, failure.available,
                     failure.largest_run, lco_ra_failure_is_fragmented(&failure) ? ", fragmented" : "");
         } else if (failure.invalid_home) {
            snprintf(error, error_size, "invalid physical assignment for interval %u", failure.interval);
         } else if (!assignments) {
            snprintf(error, error_size, "interval allocator: out of memory");
         } else if (failure.out_of_memory) {
            snprintf(error, error_size, "interval allocator: out of memory");
         } else {
            /* lco_ra_allocate_intervals also rejects malformed intervals
             * (zero size, non-power-of-two alignment, class not in a pool);
             * reporting those as out of memory hid the real reason. */
            snprintf(error, error_size,
                     "interval allocator: interval %u is not allocatable "
                     "(size %u, alignment %u)",
                     failure.interval, failure.required, failure.alignment);
         }
      }
      if (failure.valid && !record_conflicting_temps(program, intervals, assignments, interval_count,
                                                     parent, offset, classes)) {
         program->ra.demand = (struct lco_ra_demand){0};
         place_oom(program, error, error_size);
      }
      if (plan && (program->failure == LCO_FAILURE_SCC_EXHAUSTED ||
                   program->failure == LCO_FAILURE_LANE_MASK_EXHAUSTED ||
                   (plan->plan_scalar && program->failure == LCO_FAILURE_SGPR_EXHAUSTED) ||
                   program->failure == LCO_FAILURE_VGPR_EXHAUSTED)) {
         bool ok = lco_cfg_compute_idom(&cfg) && lco_cfg_compute_loop_depth(&cfg);
         if (ok && program->failure == LCO_FAILURE_LANE_MASK_EXHAUSTED) {
            plan->edit = LCO_RA_SPLIT_GATE;
            ok = select_gate_split(program, &cfg, intervals, interval_count, failure.interval,
                                   assignments, &plan->victims);
         } else if (ok && program->failure == LCO_FAILURE_SCC_EXHAUSTED) {
            plan->edit = LCO_RA_SAVE_SCC;
            enum lco_failure_reason failure = lco_plan_scc_splits(program, &cfg, &live, &ranges, &plan->conditions, error, error_size);
            if (failure != LCO_FAILURE_NONE)
               program->failure = failure;
         } else if (ok && program->failure == LCO_FAILURE_SGPR_EXHAUSTED) {
            plan->edit = LCO_RA_PARK_SCALAR;
            const struct lco_ra_demand *d = &program->ra.demand;
            const unsigned target = LCO_ABI_ORDINARY_SGPR_COUNT - 4;
            const unsigned want = d->live > target ? d->live - target + 4 : 1;
            ok = lco_plan_scalar_splits(program, &cfg, &live, &ranges, target,
                                        d->pressure_block, d->pressure_instr, want, &plan->scalar);
         } else if (ok) {
            plan->edit = LCO_RA_SPILL_VECTOR;
            ok = select_vector_spills(program, &cfg, &live, &ranges, spill_round, &plan->victims);
         }
         if (!ok) {
            program->ra.demand = (struct lco_ra_demand){0};
            place_oom(program, error, error_size);
         }
      }
      lco_liveness_finish(&live);
      place_note_refusal(error && error_size ? error : NULL);
      free(ties.items);
      free(assignments);
      free(resource_segments);
      free(intervals);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(offset);
      free(parent);
      free(classes);
      return false;
   }

   lco_liveness_finish(&live);
   uint32_t *reg_of_temp = malloc(temp_count * sizeof(*reg_of_temp));
   if (temp_count && !reg_of_temp) {
      free(assignments);
      free(resource_segments);
      free(intervals);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return place_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t)
      reg_of_temp[t] = UINT32_MAX;
   /* One bucket per union-find root: the writeback below used to scan every
    * temporary for every tuple interval, which is O(temps^2) on a wide file.
    * Built here and released after the walk; nothing between the two points
    * returns except the overflow check, which frees them explicitly. */
   const uint32_t bucket_count = temp_count ? temp_count : 1;
   uint32_t *group_head = malloc(bucket_count * sizeof(*group_head));
   uint32_t *group_next = malloc(bucket_count * sizeof(*group_next));
   if (!group_head || !group_next) {
      free(group_head);
      free(group_next);
      free(reg_of_temp);
      free(assignments);
      free(resource_segments);
      free(intervals);
      lco_live_ranges_finish(&ranges);
      lco_cfg_finish(&cfg);
      free(offset);
      free(parent);
      free(classes);
      free(ties.items);
      return place_oom(program, error, error_size);
   }
   memset(group_head, 0xff, bucket_count * sizeof(*group_head));
   for (uint32_t t = 0; t < temp_count; ++t) {
      const uint32_t root = place_find(parent, offset, t);
      group_next[t] = group_head[root];
      group_head[root] = t;
   }
   for (size_t i = 0; i < interval_count; ++i) {
      if (intervals[i].id == UINT32_MAX ||
          intervals[i].id >= temp_count || !assignments[i].assigned)
         continue;
      const uint32_t id = intervals[i].id;
      if (intervals[i].size == 1) {
         reg_of_temp[id] = assignments[i].reg;
         continue;
      }
      const uint32_t root = place_find(parent, offset, id);
      const uint32_t base = assignments[i].reg;
      const uint32_t id_offset = offset[id];
      /* The number of temporaries that map to this root can exceed the run
       * length: two temporaries may share a slot when their live ranges are
       * disjoint (coalescing), which the group validation approved. */
      for (uint32_t t = group_head[root]; t != UINT32_MAX; t = group_next[t]) {
         if (offset[t] < id_offset ||
             base + (offset[t] - id_offset) > UINT32_MAX - 1) {
            free(group_head);
            free(group_next);
            free(reg_of_temp);
            free(assignments);
            free(resource_segments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            lco_cfg_finish(&cfg);
            free(offset);
            free(parent);
            free(classes);
            free(ties.items);
            return place_error(error, error_size,
                                "interval allocator: tuple offset overflow");
         }
         reg_of_temp[t] = base + (offset[t] - id_offset);
      }
   }
   free(group_head);
   free(group_next);
   /* Ties the allocator could not satisfy get their copy here, where the
    * registers are known.  Descending order so an insertion never invalidates a
    * recorded index that has not been handled yet. */
   for (size_t t = ties.count; t-- > 0;) {
      struct place_tie *tie = &ties.items[t];
      if (!tie->block || tie->def_temp >= temp_count ||
          tie->src_temp >= temp_count ||
          tie->index >= tie->block->instruction_count)
         continue;
      /* Keep a coalesced source's logical identity until assignments are
       * applied. Only an inserted copy introduces a new reaching definition. */
      if (reg_of_temp[tie->def_temp] != reg_of_temp[tie->src_temp]) {
         struct lco_instr *tied = tie->block->instructions[tie->index];
         struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
         if (!copy) {
            free(ties.items);
            free(reg_of_temp);
            free(assignments);
            free(resource_segments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            lco_cfg_finish(&cfg);
            free(offset);
            free(parent);
            free(classes);
            return place_oom(program, error, error_size);
         }
         copy->num_defs = 1;
         copy->defs[0] = tied->defs[0];
         copy->gate = tied->gate;
         copy->num_srcs = 1;
         copy->srcs[0] = tied->srcs[tie->tie];
         if (!lco_block_insert_instr_at(tie->block, tie->index, copy)) {
            free(copy);
            free(ties.items);
            free(reg_of_temp);
            free(assignments);
            free(resource_segments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            lco_cfg_finish(&cfg);
            free(offset);
            free(parent);
            free(classes);
            return place_oom(program, error, error_size);
         }
         tied->srcs[tie->tie] = tied->defs[0];
      }
   }
   free(ties.items);

   /* A definition with no use still writes a register.  Sharing one scratch
    * register for all of them (r0 was the old rule) clobbers a live value: the
    * randomized allocator test caught a dead definition writing over a
    * temporary whose range still covered that instruction, so the value read
    * afterwards was the dead one.  Such definitions get a real interval from
    * the bridge below and an ordinary allocation; anything the bridge cannot
    * place is reported as missing instead of silently sharing r0. */

   /* Project the assignment onto a candidate stream. Publish the checked
    * operands in place so callers retain their instruction and block handles. */
   struct lco_program physical = {0};
   bool verified = lco_ra_check_scc(program, error, error_size);
   if (verified && (!lco_record_operand_values(program) || !lco_program_clone(program, &physical)))
      verified = place_oom(program, error, error_size);
   unsigned max_sgpr = 0, max_vgpr = 0;
   if (verified && !place_apply_assignments(&physical, reg_of_temp, temp_count, &max_sgpr, &max_vgpr)) {
      program->failure = LCO_FAILURE_INVALID_IR;
      verified = place_error(error, error_size, "interval allocator: a temporary had no interval");
   }
   if (verified) {
      /* The word replay proves the assignment; it does not make it.  It builds
       * the CFG, indexes every write and runs a search per source operand, and
       * it used to run on every placement - including each of the up to five
       * rounds a difficult shader takes.  The switches that ask for validation
       * keep it: LCO_VALIDATE_PASSES already covers every boundary, and
       * LCO_RA_VERIFY names this check directly. */
      /* An assertion build runs it by default: the replay is the only check
       * that would notice a wrong interference decision - the interval-home
       * replay below re-runs the same model's own spans - and it costs 3.4%
       * of a corpus compile (measured: 290.5 -> 300.3 ms over 38 programs).
       * A release build keeps it behind the flags. */
#ifndef NDEBUG
      const bool verify_words = true;
#else
      const bool verify_words = lco_flag_value(LCO_FLAG_RA_VERIFY) != NULL ||
                                lco_flag_bool(LCO_FLAG_VALIDATE_PASSES);
#endif
      if (verify_words) {
         program->failure = lco_ra_verify_values(program, &physical, error, error_size);
         verified = program->failure == LCO_FAILURE_NONE;
      }
      verified = verified &&
                 place_replay_interference(program, &ranges, reg_of_temp, temp_count, error, error_size);
   }
   if (verified && lco_program_has_virtual_gates(program) && !lco_check_predicate_uses(&physical, &cfg, true, error, error_size)) {
      program->failure = physical.failure;
      verified = false;
   }
   if (verified && !place_check_tuple_alignment(&physical, error, error_size)) {
      program->failure = LCO_FAILURE_INVALID_IR;
      verified = false;
   }
   if (verified) {
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *ins = block->instructions[i];
            const struct lco_instr *placed = physical.blocks[b]->instructions[i];
            ins->gate = placed->gate;
            memcpy(ins->defs, placed->defs, ins->num_defs * sizeof(*ins->defs));
            memcpy(ins->srcs, placed->srcs, ins->num_srcs * sizeof(*ins->srcs));
         }
      }
   }
   lco_program_finish(&physical);
   free(reg_of_temp);
   free(assignments);
   free(resource_segments);
   free(intervals);
   lco_live_ranges_finish(&ranges);
   lco_cfg_finish(&cfg);
   free(offset);
   free(parent);
   free(classes);

   if (!verified)
      return false;
   if (lco_flag_value(LCO_FLAG_DEBUG_CONVEX_GROUPS)) {
      for (size_t b = 0; b < program->block_count; ++b)
         for (size_t i = 0; i < program->blocks[b]->instruction_count; ++i) {
            const struct lco_instr *instr = program->blocks[b]->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            if (info->def_group_size < 2)
               continue;
            fprintf(stderr, "convex after %s:", info->name);
            for (unsigned d = 0; d < instr->num_defs; ++d)
               fprintf(stderr, " d%u=%s%u", d,
                       instr->defs[d].kind == LCO_INDEX_FIXED ? "" : "t",
                       instr->defs[d].value);
            fprintf(stderr, "\n");
         }
   }
   if (lco_flag_value(LCO_FLAG_DEBUG_CONVEX_GROUPS) &&
       lco_alloc_live_blocks() != live_entry) {
      fprintf(stderr,
              "interval allocator: live %zu -> %zu (temps %u, intervals %u)\n",
              live_entry, lco_alloc_live_blocks(), temp_count,
              (unsigned)interval_count);
      lco_alloc_dump_since(serial_entry, stderr);
   }
   *num_sgprs = max_sgpr;
   *num_vgprs = max_vgpr;
   program->sgpr_count = max_sgpr;
   program->vgpr_count = max_vgpr;
   return true;
}
