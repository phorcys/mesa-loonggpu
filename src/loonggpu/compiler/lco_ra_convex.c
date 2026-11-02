/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_ra_convex.h"

#include "lco_abi.h"
#include "lco_alloc.h"
#include "lco_cfg.h"
#include "lco_liveness.h"
#include "lco_opcodes.h"
#include "lco_ra_internal.h"
#include "lco_ra_intervals.h"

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
convex_error(char *error, size_t error_size, const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return false;
}

/* Same contract as convex_error(), with the offending operand in the message:
 * "alignment is not satisfied" alone does not say which instruction or which
 * register, and that is what the caller needs to decide whether the model or
 * the program is wrong. */
__attribute__((format(printf, 3, 4))) static bool
convex_errorf(char *error, size_t error_size, const char *format, ...)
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
 * convex_error would surface as UNENCODABLE (a permanent refusal). */
static bool
convex_oom(struct lco_program *program, char *error, size_t error_size)
{
   if (program)
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return convex_error(error, error_size, "convex allocator: out of memory");
}

/* Two-address ties the allocator is asked to satisfy directly.
 *
 * convex_lower_two_address() materialises every tie as `D = p_copy S` before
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
struct convex_tie {
   struct lco_block *block;
   size_t index;
   uint32_t def_temp;
   uint32_t src_temp;
   unsigned tie;
};

struct convex_ties {
   struct convex_tie *items;
   size_t count;
   size_t capacity;
};

static bool
convex_ties_push(struct convex_ties *ties, const struct convex_tie *tie)
{
   if (ties->count == ties->capacity) {
      const size_t capacity = ties->capacity ? ties->capacity * 2 : 16;
      struct convex_tie *grown =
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
convex_lower_two_address(struct lco_program *program, struct convex_ties *ties,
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
            return convex_error(error, error_size,
                                "convex allocator: malformed two-address");
         /* Every lane of a multi-definition group needs its own copy: the
          * single-lane form only tied defs[0]/srcs[src_index], so an atomic
          * pair left the second lane reading the producer's register while
          * the destination was another (caught by the post-RA alias check).
          * All copies are inserted before the instruction, so its final index
          * is i + inserted. */
         unsigned inserted = 0;
         for (unsigned tied = 0; tied < tied_count; ++tied) {
            const unsigned s = src_index + tied;
            if (s >= instr->num_srcs)
               return convex_error(error, error_size,
                                   "convex allocator: malformed two-address");
            const struct lco_index def = instr->defs[tied];
            const struct lco_index src = instr->srcs[s];
            const bool same = def.kind == src.kind && def.value == src.value &&
                              def.reg_class == src.reg_class;
            if (same)
               continue;
            if (def.kind != LCO_INDEX_TEMP || src.kind != LCO_INDEX_TEMP ||
                def.reg_class != src.reg_class)
               return convex_error(
                  error, error_size,
                  "convex allocator: mixed/fixed two-address operands are not "
                  "supported");
            /* A single-lane tie between two temporaries is left for the
             * allocator: it is asked to place the destination in the source's
             * register, and the copy is only inserted when it cannot.  Group
             * ties keep the immediate copy, because their lanes are one
             * interval each and the preference would only cover the first. */
            if (tied_count == 1 && ties) {
               if (!convex_ties_push(ties, &(struct convex_tie){
                       .block = block,
                       .index = i,
                       .def_temp = def.value,
                       .src_temp = src.value,
                       .tie = s,
                   }))
                  return convex_oom(program, error, error_size);
               continue;
            }
            struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
            if (!copy)
               return convex_oom(program, error, error_size);
            copy->num_defs = 1;
            copy->defs[0] = def;
            copy->num_srcs = 1;
            copy->srcs[0] = src;
            if (!lco_block_insert_instr_at(block, i, copy)) {
               free(copy);
               return convex_oom(program, error, error_size);
            }
            instr->srcs[s] = def;
            ++inserted;
         }
         i += inserted;
      }
   }
   return true;
}
static uint32_t
convex_find(uint32_t *parent, uint32_t *offset, uint32_t t)
{
   if (parent[t] == t)
      return t;
   const uint32_t parent_t = parent[t];
   const uint32_t root = convex_find(parent, offset, parent_t);
   offset[t] += offset[parent_t];
   parent[t] = root;
   return root;
}

static void
convex_record_group(struct lco_ra_group_member *groups, uint32_t temp,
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
convex_group(const struct lco_index *members, unsigned count,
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
   const uint32_t root0 = convex_find(parent, offset, members[0].value);
   const uint32_t base_offset = offset[members[0].value];
   for (unsigned i = 1; i < count; ++i) {
      const uint32_t root = convex_find(parent, offset, members[i].value);
      const uint32_t wanted = base_offset + i;
      if (root == root0) {
         if (offset[members[i].value] != wanted)
            return convex_errorf(
               error, error_size,
               "convex allocator: inconsistent overlapping tuple groups "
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
      convex_record_group(groups, members[i].value, root0, base_offset + i,
                          count, alignment);
   return true;
}

static bool
convex_compute_groups(const struct lco_program *program, const uint8_t *classes,
                      uint32_t *parent, uint32_t *offset,
                      struct lco_ra_group_member *groups, char *error,
                      size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         /* Parallel-copy groups are included: the linear allocator materializes
          * those copies itself and so never allocates their defs, but this
          * allocator rewrites them like ordinary definitions and the packer
          * then needs the run to be consecutive and aligned (p_parallelcopy2/4
          * used to fail here with "tuple definition alignment"). */
         if (info->def_group_size > 1 && info->two_address_src < 0 &&
             info->def_group_size <= instr->num_defs &&
             !convex_group(instr->defs, info->def_group_size,
                           instr->defs[0].reg_class, program->next_temp,
                           parent, offset, groups,
                           info->def_group_alignment ? info->def_group_alignment
                                                     : 1,
                           info->name, error, error_size))
            return false;
         if (info->src_group_size > 1 &&
             info->src_group_size <= instr->num_srcs &&
             !convex_group(instr->srcs, info->src_group_size,
                           instr->srcs[0].reg_class, program->next_temp,
                           parent, offset, groups,
                           info->src_group_alignment ? info->src_group_alignment
                                                     : 1,
                           info->name, error, error_size))
            return false;
         unsigned wide_pairs = 0;
         switch (info->format) {
         case LCO_FORMAT_VOP1_WIDE:
         case LCO_FORMAT_VOP2_WIDE_MIXED:
            wide_pairs = 1;
            break;
         case LCO_FORMAT_VOP2_WIDE:
            wide_pairs = 2;
            break;
         case LCO_FORMAT_VOP3_WIDE:
            wide_pairs = 3;
            break;
         default:
            break;
         }
         for (unsigned pair = 0; pair < wide_pairs; ++pair) {
            const unsigned s = pair * 2;
            if (s + 1 >= instr->num_srcs)
               break;
            const struct lco_index a = instr->srcs[s];
            const struct lco_index b = instr->srcs[s + 1];
            if (a.kind != LCO_INDEX_TEMP || b.kind != LCO_INDEX_TEMP)
               continue;
            const struct lco_index members[2] = {a, b};
            if (!convex_group(members, 2, LCO_REG_VGPR, program->next_temp,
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
            if (!convex_group(members, width, LCO_REG_SGPR,
                              program->next_temp, parent, offset, groups, 1,
                              info->name, error, error_size))
               return false;
         }
      }
   }
   return true;
}
/* SCC is one system register: the packer encodes selector 0x80 and neither
 * register file sees it.  The linear allocator assigns that value when it meets
 * the definition; here the temporaries are rewritten to the fixed selector up
 * front so the interval view never builds an interval for a class no pool can
 * serve. */
static bool
convex_fix_scc(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            struct lco_index *def = &instr->defs[d];
            if (def->kind == LCO_INDEX_TEMP &&
                def->reg_class == LCO_REG_SCC)
               *def = lco_fixed(LCO_REG_SCC, 0x80);
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            struct lco_index *src = &instr->srcs[s];
            if (src->kind == LCO_INDEX_TEMP &&
                src->reg_class == LCO_REG_SCC)
               *src = lco_fixed(LCO_REG_SCC, 0x80);
         }
      }
   }
   return true;
}

/* A fixed operand names a physical register, so the file bounds the walk
 * enforces in lco_pool_reserve() have to be applied here too.  Without this
 * the interval builder turns an out-of-range selector into the generic
 * "interval is not allocatable" refusal instead of naming the register. */
static bool
convex_check_fixed_bounds(struct lco_program *program, char *error,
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
               limit = LCO_ABI_VISIBLE_VGPR_COUNT;
               break;
            default:
               continue;
            }
            if (index.value >= limit) {
               program->failure = LCO_FAILURE_INVALID_IR;
               return convex_errorf(
                  error, error_size,
                  "fixed %s register %u exceeds the LG200 register file", name,
                  index.value);
            }
         }
      }
   }
   return true;
}

static bool
convex_uses_lane_masks(const struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].reg_class == LCO_REG_LANE_MASK)
               return true;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
               return true;
      }
   }
   return false;
}
static bool
convex_classes(const struct lco_program *program, uint8_t *classes,
               const struct convex_ties *ties, char *error, size_t error_size)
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
            if (pending)
               continue;
            if (src_index >= instr->num_srcs || instr->num_defs == 0 ||
                def.kind != src.kind || def.value != src.value ||
                def.reg_class != src.reg_class)
               return convex_error(
                  error, error_size,
                  "convex allocator: two-address lowering left a mismatch");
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
                index.reg_class != LCO_REG_LANE_MASK)
               return convex_error(
                  error, error_size,
                  "convex allocator: unsupported register class");
            if (classes[index.value] == LCO_REG_CLASS_COUNT)
               classes[index.value] = (uint8_t)index.reg_class;
            else if (classes[index.value] != (uint8_t)index.reg_class)
               return convex_error(
                  error, error_size,
                  "convex allocator: a temporary changes register class");
         }
      }
   }
   return true;
}

/* True when the temporaries never hold a value at the same time: a tuple can
 * then ask them to share one register (coalescing).  A wrapping (loop-carried)
 * range or a missing one is never disjoint. */
static bool
convex_ranges_disjoint(const struct lco_live_ranges *ranges, uint32_t a,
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

bool
lco_assign_registers_convex(struct lco_program *program, unsigned *num_sgprs,
                            unsigned *num_vgprs, char *error,
                            size_t error_size)
{
   if (!program || !num_sgprs || !num_vgprs)
      return convex_error(error, error_size, "convex allocator: bad arguments");
   if (!convex_check_fixed_bounds(program, error, error_size))
      return false;
   const size_t live_entry = lco_alloc_live_blocks();
   const size_t serial_entry = lco_alloc_serial();
   const uint32_t temp_count = program->next_temp;
   uint8_t *classes = calloc(temp_count ? temp_count : 1, sizeof(*classes));
   uint32_t *parent = malloc((temp_count ? temp_count : 1) * sizeof(*parent));
   uint32_t *offset = calloc(temp_count ? temp_count : 1, sizeof(*offset));
   if (!classes || !parent || !offset) {
      free(offset);
      free(parent);
      free(classes);
      return convex_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      classes[t] = LCO_REG_CLASS_COUNT;
      parent[t] = t;
   }
   struct convex_ties ties = {0};
   if (!convex_lower_two_address(program, &ties, error, error_size)) {
      free(ties.items);
      free(offset);
      free(parent);
      free(classes);
      return false;
   }
   convex_fix_scc(program);
   struct lco_ra_group_member *groups =
      calloc(temp_count ? temp_count : 1, sizeof(*groups));
   if (!groups) {
      free(offset);
      free(parent);
      free(classes);
      return convex_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      groups[t].root = t;
      groups[t].size = 1;
      groups[t].alignment = 1;
   }
   if (!convex_classes(program, classes, &ties, error, error_size) ||
       !convex_compute_groups(program, classes, parent, offset, groups, error,
                             error_size)) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      return false;
   }
   /* Record every temporary's final group after the unions: a later group can
    * absorb an earlier leader, so the root is only known now.  The run length
    * is max(offset)+1 over the members, not the width the first group recorded:
    * a transitive merge ({a,b} then {b,c}) widens the run past either group. */
   for (uint32_t t = 0; t < temp_count; ++t) {
      groups[t].root = convex_find(parent, offset, t);
      groups[t].offset = offset[t];
   }
   /* The ranges are needed twice: the group validation below asks whether two
    * temporaries a tuple wants in one register are ever live at the same time,
    * and the interval view consumes them once the groups are final. */
   /* lco_live_ranges_build treats a failed CFG build as "not resolvable" and
    * still returns true (its callers may only need straight-line ranges).
    * This allocator needs the loop/phi edges, so ask for the CFG explicitly:
    * a build failure is an allocation failure, and a valid program whose CFG
    * cannot be resolved is a shape the allocator must refuse. */
   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return convex_error(error, error_size,
                          "convex allocator: out of memory");
   }
   const bool cfg_resolvable = cfg.resolvable;
   lco_cfg_finish(&cfg);
   if (!cfg_resolvable) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      program->failure = LCO_FAILURE_UNSUPPORTED;
      return convex_error(error, error_size,
                          "convex allocator: the CFG is not resolvable");
   }
   struct lco_live_ranges ranges;
   if (!lco_live_ranges_build(program, &ranges)) {
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return convex_error(error, error_size,
                          "convex allocator: cannot build live ranges");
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
      lco_live_ranges_finish(&ranges);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return convex_error(error, error_size,
                          "convex allocator: out of memory");
   }
   if (temp_count) {
      uint32_t *members = calloc(temp_count, sizeof(*members));
      uint32_t *max_offset = calloc(temp_count, sizeof(*max_offset));
      uint32_t *group_align = calloc(temp_count, sizeof(*group_align));
      uint32_t *slot_gen = calloc(temp_count, sizeof(*slot_gen));
      uint32_t *slot_head = calloc(temp_count, sizeof(*slot_head));
      uint32_t *next_in_slot = calloc(temp_count, sizeof(*next_in_slot));
      if (!members || !max_offset || !group_align || !slot_gen || !slot_head ||
          !next_in_slot) {
         free(members);
         free(max_offset);
         free(group_align);
         free(slot_gen);
         free(slot_head);
         free(next_in_slot);
         free(groups);
         free(offset);
         free(parent);
         free(classes);
         return convex_oom(program, error, error_size);
      }
      bool conflict = false, count_conflict = false;
      uint32_t conflict_temp = 0, conflict_root = 0, conflict_slot = 0;
      uint32_t conflict_owner = 0;
      for (uint32_t root = 0, generation = 0;
           root < temp_count && !conflict; ++root) {
         if (groups[root].root != root)
            continue;
         ++generation;
         uint32_t slots = 0, max_slot = 0;
         for (uint32_t t = 0; t < temp_count && !conflict; ++t) {
            if (groups[t].root != root)
               continue;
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
                  if (!convex_ranges_disjoint(&ranges, other, t)) {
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
      free(members);
      free(max_offset);
      free(group_align);
      free(slot_gen);
      free(slot_head);
      free(next_in_slot);
      if (conflict) {
         free(groups);
         free(offset);
         free(parent);
         free(classes);
         if (count_conflict)
            return convex_errorf(
               error, error_size,
               "convex allocator: overlapping tuple groups (root t%u has %u "
               "distinct slots but its run ends at offset %u)",
               conflict_root, conflict_owner, conflict_slot);
         return convex_errorf(
            error, error_size,
            "convex allocator: overlapping tuple groups (t%u wants offset %u "
            "of root t%u, already held by t%u - the two groups require these "
            "temporaries in one register, which needs coalescing)",
            conflict_temp, conflict_slot, conflict_root, conflict_owner);
      }
   }

   uint32_t *def_block = calloc(temp_count ? temp_count : 1,
                                sizeof(*def_block));
   uint32_t *pin_end = malloc((temp_count ? temp_count : 1) * sizeof(*pin_end));
   bool *carried = calloc(temp_count ? temp_count : 1, sizeof(*carried));
   if (!def_block || !pin_end || !carried) {
      free(def_block);
      free(pin_end);
      free(carried);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      return convex_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t) {
      def_block[t] = UINT32_MAX;
      pin_end[t] = UINT32_MAX;
   }
   /* Both helpers only fail on allocation.  Falling back to "no definitions"
    * or "nothing is loop-carried" silently changes the allocation (and often
    * the bytes) under memory pressure, and the streamout sweep caught the
    * second form turning into an unencodable assignment. */
   if (temp_count && !lco_first_defs(program, NULL, def_block, NULL)) {
      free(def_block);
      free(pin_end);
      free(carried);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return convex_error(error, error_size,
                          "convex allocator: out of memory");
   }
   if (temp_count && !lco_program_mark_loop_carried(program, def_block,
                                                    carried, pin_end)) {
      free(def_block);
      free(pin_end);
      free(carried);
      free(groups);
      free(offset);
      free(parent);
      free(classes);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return convex_error(error, error_size,
                          "convex allocator: out of memory");
   }
   free(def_block);
   free(carried);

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
      lco_live_ranges_finish(&ranges);
      free(groups);
      free(pin_end);
      free(offset);
      free(parent);
      free(classes);
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY
                             : LCO_FAILURE_UNSUPPORTED;
      return convex_error(error, error_size,
                          oom ? "convex allocator: out of memory"
                              : "convex allocator: cannot build intervals");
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
      /* The tied read happens before the write inside the instruction, so an
       * operand that dies here is dead one position earlier than the range view
       * says.  Without this the two intervals overlap at the instruction and the
       * preference is refused by construction. */
      if (intervals[src_index].end >= intervals[def_index].start &&
          intervals[src_index].end > 0)
         intervals[src_index].end = intervals[def_index].start - 1;
      if (intervals[def_index].start > intervals[src_index].end) {
         intervals[def_index].has_prefer_interval = true;
         intervals[def_index].prefer_interval = (uint32_t)src_index;
      }
   }

   bool reserved_sgpr[LCO_ABI_ORDINARY_SGPR_COUNT] = {0};
   bool reserved_vgpr[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   const bool uses_lane_masks = convex_uses_lane_masks(program);
   /* The lane-mask window exists only when the program writes a compare
    * result.  Reserving s0-s3 unconditionally pushed every ordinary scalar of
    * a lane-mask-free shader past the window (and, with the stage roots, past
    * s7), while the walk only reserves it when it can be used.  An unused
    * window is not a correctness constraint; a *fixed* lane-mask operand that
    * aliases it still is, and those registers are reserved by the operand scan
    * further down. */
   unsigned lane_mask_limit = uses_lane_masks ? 4 : 0;
   bool reserved_lane_mask[LCO_ABI_LANE_MASK_WINDOW] = {0};
   if (uses_lane_masks && program->stage == MESA_SHADER_COMPUTE)
      lane_mask_limit = 11;
   else if (uses_lane_masks && program->stage == MESA_SHADER_GEOMETRY) {
      lane_mask_limit = LCO_ABI_LANE_MASK_WINDOW;
      static const unsigned gs_fixed[] = {0, 1, 2, 4, 5, 6, 7, 11};
      for (unsigned i = 0; i < 8; ++i)
         reserved_lane_mask[gs_fixed[i]] = true;
   }
   for (unsigned s = 0; s < lane_mask_limit; ++s)
      reserved_sgpr[s] = true;
   /* A fixed operand names a physical register the program reads or writes
    * (interpolant inputs, exports, descriptor roots).  The linear walk pins
    * those registers per use; the interval allocator has no per-use pin here,
    * so it must treat every fixed operand's register as unavailable.  Without
    * this, a fragment shader that reads v0-v7 could have a temporary assigned
    * over a live interpolant (CTS: wrong images under LCO_RA_CONVEX=1). */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned k = 0; k < instr->num_defs + instr->num_srcs; ++k) {
            const struct lco_index index =
               k < instr->num_defs ? instr->defs[k]
                                   : instr->srcs[k - instr->num_defs];
            if (index.kind != LCO_INDEX_FIXED)
               continue;
            /* A texture descriptor is named only by its base SGPR while the
             * hardware reads the whole window (eight image words, four
             * sampler words).  For a fixed base those tails are physical
             * registers with no temporary of their own, so reserve them;
             * otherwise a temporary lands inside the descriptor window and
             * silently changes it.  Buffer descriptors list all four words as
             * explicit operands, so their tails are already covered by the
             * per-operand reservation above. */
            unsigned width = 0;
            if (k >= instr->num_defs)
               width = lco_descriptor_width(instr, k - instr->num_defs);
            if (index.reg_class == LCO_REG_VGPR &&
                index.value < LCO_ABI_VISIBLE_VGPR_COUNT)
               reserved_vgpr[index.value] = true;
            else if (index.reg_class == LCO_REG_SGPR &&
                     index.value < LCO_ABI_ORDINARY_SGPR_COUNT) {
               reserved_sgpr[index.value] = true;
               if (index.value < lane_mask_limit)
                  reserved_lane_mask[index.value] = true;
               for (unsigned tail = 1;
                    tail < width &&
                    index.value + tail < LCO_ABI_ORDINARY_SGPR_COUNT;
                    ++tail) {
                  reserved_sgpr[index.value + tail] = true;
                  if (index.value + tail < lane_mask_limit)
                     reserved_lane_mask[index.value + tail] = true;
               }
            }
            else if (index.reg_class == LCO_REG_LANE_MASK) {
               if (index.value < LCO_ABI_LANE_MASK_WINDOW)
                  reserved_lane_mask[index.value] = true;
               /* A lane mask is physically an ordinary scalar, so a fixed
                * selector outside the allocation window still has to keep its
                * register away from ordinary temporaries. */
               if (index.value < LCO_ABI_ORDINARY_SGPR_COUNT)
                  reserved_sgpr[index.value] = true;
            }
         }
      }
   }
   switch (program->stage) {
   case MESA_SHADER_COMPUTE:
      /* Kernarg s6/s7, group id s11-s13, and local invocation id v0-v2.  The
       * lane-mask window above widens to s0-s10 when masks are present. */
      reserved_sgpr[6] = reserved_sgpr[7] = true;
      reserved_lane_mask[6] = reserved_lane_mask[7] = true;
      reserved_sgpr[11] = reserved_sgpr[12] = reserved_sgpr[13] = true;
      for (unsigned v = 0; v < 3; ++v)
         reserved_vgpr[v] = true;
      break;
   case MESA_SHADER_VERTEX:
      /* The constant root s4-s7 and attribute root s8-s11 windows are
       * driver-provided only when this stage reads a descriptor or a vertex
       * input.  The walk reserves s0-s11 in that case (the low four are kept
       * together with the root window) and nothing otherwise, so a vertex
       * shader that names neither can use the registers for its own
       * temporaries. */
      if (program->uses_ubo || program->uses_ssbo ||
          program->uses_vertex_inputs)
         for (unsigned s = 0; s < 12; ++s)
            reserved_sgpr[s] = true;
      break;
   case MESA_SHADER_GEOMETRY:
   case MESA_SHADER_FRAGMENT:
      /* The constant/resource roots occupy s0-s7 for these stages when the
       * shader names a descriptor, exactly as in the walk.  The geometry emit
       * path's fixed s0/s1/s2/s11 writes are named as operands and reserved
       * by the scan above; its lane-mask window widens above. */
      if (program->uses_ubo || program->uses_ssbo || program->uses_texture)
         for (unsigned s = 0; s < 8; ++s)
            reserved_sgpr[s] = true;
      break;
   default:
      break;
   }
   struct lco_ra_pool pools[LCO_REG_CLASS_COUNT] = {0};
   pools[LCO_REG_VGPR] = (struct lco_ra_pool){
      .base = 0, .limit = LCO_ABI_VISIBLE_VGPR_COUNT,
      .reserved = reserved_vgpr};
   pools[LCO_REG_SGPR] = (struct lco_ra_pool){
      .base = 0, .limit = LCO_ABI_ORDINARY_SGPR_COUNT,
      .reserved = reserved_sgpr};
   pools[LCO_REG_LANE_MASK] = (struct lco_ra_pool){
      .base = 0, .limit = lane_mask_limit, .reserved = reserved_lane_mask};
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
         switch (interval ? interval->reg_class : LCO_REG_CLASS_COUNT) {
         case LCO_REG_VGPR:
            program->failure = LCO_FAILURE_VGPR_EXHAUSTED;
            break;
         case LCO_REG_SGPR:
            program->failure = LCO_FAILURE_SGPR_EXHAUSTED;
            break;
         case LCO_REG_LANE_MASK:
            program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
            break;
         default:
            break;
         }
         if (!program->ra_demand.valid && interval) {
            program->ra_demand.valid = true;
            program->ra_demand.reg_class = interval->reg_class;
            program->ra_demand.required = failure.required;
            program->ra_demand.available = failure.available;
         }
      } else if (failure.out_of_memory) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      }
      if (error && error_size) {
         if (failure.valid) {
            const char *class_name = "unknown";
            if (failure.interval < interval_count) {
               switch (intervals[failure.interval].reg_class) {
               case LCO_REG_VGPR: class_name = "VGPR"; break;
               case LCO_REG_SGPR: class_name = "SGPR"; break;
               case LCO_REG_LANE_MASK: class_name = "lane-mask"; break;
               default: break;
               }
            }
            /* The caller and the driver classify exhaustion by the same
             * "register file exhausted" phrase the walk emits; the counts
             * that made this refusal diagnosable stay in the message. */
            snprintf(error, error_size,
                     "convex allocator: %s register file exhausted "
                     "(%u registers needed, alignment %u, %u available)",
                     class_name, failure.required, failure.alignment,
                     failure.available);
         } else if (!assignments) {
            snprintf(error, error_size, "convex allocator: out of memory");
         } else if (failure.out_of_memory) {
            snprintf(error, error_size, "convex allocator: out of memory");
         } else {
            /* lco_ra_allocate_intervals also rejects malformed intervals
             * (zero size, non-power-of-two alignment, class not in a pool);
             * reporting those as out of memory hid the real reason. */
            snprintf(error, error_size,
                     "convex allocator: interval %u is not allocatable "
                     "(size %u, alignment %u)",
                     failure.interval, failure.required, failure.alignment);
         }
      }
      free(assignments);
      free(intervals);
      lco_live_ranges_finish(&ranges);
      free(offset);
      free(parent);
      free(classes);
      return false;
   }

   uint32_t *reg_of_temp = malloc(temp_count * sizeof(*reg_of_temp));
   if (temp_count && !reg_of_temp) {
      free(assignments);
      free(intervals);
      lco_live_ranges_finish(&ranges);
      free(offset);
      free(parent);
      free(classes);
      return convex_oom(program, error, error_size);
   }
   for (uint32_t t = 0; t < temp_count; ++t)
      reg_of_temp[t] = UINT32_MAX;
   for (size_t i = 0; i < interval_count; ++i) {
      if (intervals[i].fixed || intervals[i].id == UINT32_MAX ||
          intervals[i].id >= temp_count || !assignments[i].assigned)
         continue;
      const uint32_t id = intervals[i].id;
      if (intervals[i].size == 1) {
         reg_of_temp[id] = assignments[i].reg;
         continue;
      }
      const uint32_t root = convex_find(parent, offset, id);
      const uint32_t base = assignments[i].reg;
      const uint32_t id_offset = offset[id];
      /* The number of temporaries that map to this root can exceed the run
       * length: two temporaries may share a slot when their live ranges are
       * disjoint (coalescing), which the group validation approved. */
      for (uint32_t t = 0; t < temp_count; ++t) {
         if (convex_find(parent, offset, t) != root)
            continue;
         if (offset[t] < id_offset ||
             base + (offset[t] - id_offset) > UINT32_MAX - 1) {
            free(reg_of_temp);
            free(assignments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            free(offset);
            free(parent);
            free(classes);
            return convex_error(error, error_size,
                                "convex allocator: tuple offset overflow");
         }
         reg_of_temp[t] = base + (offset[t] - id_offset);
      }
   }
   /* Ties the allocator could not satisfy get their copy here, where the
    * registers are known.  Descending order so an insertion never invalidates a
    * recorded index that has not been handled yet. */
   for (size_t t = ties.count; t-- > 0;) {
      struct convex_tie *tie = &ties.items[t];
      if (!tie->block || tie->def_temp >= temp_count ||
          tie->src_temp >= temp_count ||
          tie->index >= tie->block->instruction_count)
         continue;
      bool inserted = false;
      if (reg_of_temp[tie->def_temp] != reg_of_temp[tie->src_temp]) {
         struct lco_instr *tied = tie->block->instructions[tie->index];
         struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
         if (!copy) {
            free(ties.items);
            free(reg_of_temp);
            free(assignments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            free(offset);
            free(parent);
            free(classes);
            return convex_oom(program, error, error_size);
         }
         copy->num_defs = 1;
         copy->defs[0] = tied->defs[0];
         copy->num_srcs = 1;
         copy->srcs[0] = tied->srcs[tie->tie];
         if (!lco_block_insert_instr_at(tie->block, tie->index, copy)) {
            free(copy);
            free(ties.items);
            free(reg_of_temp);
            free(assignments);
            free(intervals);
            lco_live_ranges_finish(&ranges);
            free(offset);
            free(parent);
            free(classes);
            return convex_oom(program, error, error_size);
         }
         inserted = true;
      }
      struct lco_instr *tied =
         tie->block->instructions[tie->index + (inserted ? 1 : 0)];
      tied->srcs[tie->tie] = tied->defs[0];
   }
   free(ties.items);

   /* A definition with no use still writes a register.  Sharing one scratch
    * register for all of them (r0 was the old rule) clobbers a live value: the
    * randomized allocator test caught a dead definition writing over a
    * temporary whose range still covered that instruction, so the value read
    * afterwards was the dead one.  Such definitions get a real interval from
    * the bridge below and an ordinary allocation; anything the bridge cannot
    * place is reported as missing instead of silently sharing r0. */

   unsigned max_sgpr = 0, max_vgpr = 0;
   bool missing = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs + instr->num_srcs; ++d) {
            struct lco_index *index =
               d < instr->num_defs ? &instr->defs[d]
                                   : &instr->srcs[d - instr->num_defs];
            /* Fixed operands are not rewritten, but the driver still has to
             * allocate their registers.  Counting only the temporaries this
             * pass assigned reported 0 VGPRs for a shader whose every vector
             * operand is fixed (texture tuple liveness), so the launch would
             * reserve fewer registers than the shader reads and writes. */
            if (index->kind == LCO_INDEX_FIXED) {
               /* p0-p3 are predicate selectors that live in the scalar
                * encoding space, not SGPR allocation slots; counting p124 as
                * s124 made every shader report 125 SGPRs. */
               if (index->reg_class == LCO_REG_LANE_MASK ||
                   (index->reg_class == LCO_REG_SGPR &&
                    index->value >= LCO_PREDICATE_BASE &&
                    index->value < LCO_PREDICATE_END))
                  continue;
               if (index->reg_class == LCO_REG_SGPR) {
                  if (index->value + 1 > max_sgpr)
                     max_sgpr = index->value + 1;
               } else if (index->reg_class == LCO_REG_VGPR) {
                  if (index->value + 1 > max_vgpr)
                     max_vgpr = index->value + 1;
               }
               continue;
            }
            if (index->kind != LCO_INDEX_TEMP)
               continue;
            if (index->value >= temp_count ||
                reg_of_temp[index->value] == UINT32_MAX) {
               missing = true;
               continue;
            }
            const uint32_t reg = reg_of_temp[index->value];
            /* lco_fixed() starts a clean index; the source modifier (neg/abs)
             * and the uniformity bit are part of the operand, not the
             * register.  Dropping them turned "v_mov -s" into "v_mov s" and
             * flipped the sign of every negated source the allocator
             * rewrote (CTS texture filtering rendered wrong images under
             * LCO_RA_CONVEX=1). */
            const uint8_t modifiers = index->modifiers;
            const uint8_t uniformity = index->uniformity;
            *index = lco_fixed(index->reg_class, reg);
            index->modifiers = modifiers;
            index->uniformity = uniformity;
            /* num_sgprs is the ordinary SGPR high-water mark, exactly as
             * the walk reports it: the lane-mask pool is a separate window
             * (the mask spill path sizes it) and a shader whose only scalar
             * writes are compare results must not report an SRAM footprint
             * it does not have.  The window is still reserved above, so an
             * ordinary temporary cannot land in it. */
            if (index->reg_class == LCO_REG_SGPR) {
               if (reg + 1 > max_sgpr)
                  max_sgpr = reg + 1;
            } else if (index->reg_class == LCO_REG_VGPR) {
               if (reg + 1 > max_vgpr)
                  max_vgpr = reg + 1;
            }
         }
      }
   }
   free(reg_of_temp);
   free(assignments);
   free(intervals);
   lco_live_ranges_finish(&ranges);
   free(offset);
   free(parent);
   free(classes);

   if (missing)
      return convex_error(error, error_size,
                          "convex allocator: a temporary had no interval");
   /* A group that was skipped above still imposes the instruction's
    * alignment on its rewritten operands.  Catch it here instead of letting
    * the packer reject an unencodable pair later. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->def_group_size > 1 && info->def_group_alignment > 1 &&
             instr->num_defs > 0 && instr->defs[0].kind == LCO_INDEX_FIXED &&
             (instr->defs[0].value % info->def_group_alignment) != 0)
            return convex_errorf(
               error, error_size,
               "convex allocator: tuple definition alignment is not "
               "satisfied (%s def r%u, alignment %u)",
               info->name, instr->defs[0].value,
               info->def_group_alignment);
         if (info->src_group_size > 1 && info->src_group_alignment > 1 &&
             instr->num_srcs > 0 && instr->srcs[0].kind == LCO_INDEX_FIXED &&
             (instr->srcs[0].value % info->src_group_alignment) != 0)
            return convex_errorf(
               error, error_size,
               "convex allocator: tuple source alignment is not satisfied "
               "(%s src r%u, alignment %u)",
               info->name, instr->srcs[0].value,
               info->src_group_alignment);
      }
   }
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
              "convex allocator: live %zu -> %zu (temps %u, intervals %u)\n",
              live_entry, lco_alloc_live_blocks(), temp_count,
              (unsigned)interval_count);
      lco_alloc_dump_since(serial_entry, stderr);
   }
   *num_sgprs = max_sgpr;
   *num_vgprs = max_vgpr;
   return true;
}
