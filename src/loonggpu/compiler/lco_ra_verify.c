/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_ra_verify.h"

#include "lco_abi.h"
#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_opcodes.h"
#include "lco_ra_internal.h"
#include "lco_ra_intervals.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

struct word_span {
   enum lco_reg_class file;
   uint32_t word, first, last, interval;
};

static int
word_span_order(const void *a, const void *b)
{
   const struct word_span *x = a, *y = b;
   if (x->file != y->file)
      return x->file < y->file ? -1 : 1;
   if (x->word != y->word)
      return x->word < y->word ? -1 : 1;
   return x->first < y->first ? -1 : x->first > y->first;
}

bool
lco_ra_verify_interval_homes(const struct lco_ra_interval *ranges, size_t count,
                             size_t optional_count, const struct lco_ra_pool *pools,
                             const struct lco_ra_interval_assignment *homes,
                             struct lco_ra_interval_failure *failure)
{
   struct word_span *spans = NULL;
   size_t used = 0, capacity = 0;
   uint32_t bad = 0;
   for (size_t i = 0; i < count; ++i) {
      const struct lco_ra_interval *r = &ranges[i];
      bad = i;
      if (i < optional_count && !homes[i].assigned)
         continue;
      if (!homes[i].assigned || r->reg_class >= LCO_REG_CLASS_COUNT || !r->size || !r->alignment ||
          (r->alignment & (r->alignment - 1)) || (r->segment_count && !r->segments))
         goto invalid;
      enum lco_reg_class file = lco_ra_assigned_file(r, homes[i].reg);
      const struct lco_ra_pool *pool = &pools[file];
      uint32_t reg = homes[i].reg;
      if (reg < pool->base || (uint64_t)reg + r->size > pool->limit ||
          reg % r->alignment || (r->fixed && reg != r->fixed_reg))
         goto invalid;
      for (unsigned k = 0; k < r->size; ++k) {
         uint32_t offset = reg + k - pool->base;
         if (!r->fixed && ((pool->reserved && pool->reserved[offset]) ||
                           (offset < 32 && (r->excluded_slots & (1u << offset)))))
            goto invalid;
         for (size_t s = 0; s < MAX2(r->segment_count, 1); ++s) {
            uint32_t first = r->start, last = r->end;
            if (r->segment_count) {
               if (r->segments[s].first > last || r->segments[s].last < first)
                  continue;
               first = MAX2(first, r->segments[s].first);
               last = MIN2(last, r->segments[s].last);
            }
            if (first > last)
               continue;
            if (used == capacity) {
               if (capacity > SIZE_MAX / (2 * sizeof(*spans)))
                  goto oom;
               capacity = capacity ? 2 * capacity : 64;
               struct word_span *grown = realloc(spans, capacity * sizeof(*spans));
               if (!grown)
                  goto oom;
               spans = grown;
            }
            spans[used++] = (struct word_span){file, reg + k, first, last, i};
         }
      }
   }
   if (used)
      qsort(spans, used, sizeof(*spans), word_span_order);
   for (size_t i = 0; i < used;) {
      const struct word_span word = spans[i];
      int64_t latest = -1, latest_virtual = -1;
      do {
         const struct word_span *span = &spans[i++];
         bad = span->interval;
         /* Fixed intervals may describe multiple reads of the same ABI
          * word or SCC value. Every virtual interval needs exclusive use. */
         if ((ranges[bad].fixed ? latest_virtual : latest) >= span->first)
            goto invalid;
         latest = MAX2(latest, (int64_t)span->last);
         if (!ranges[bad].fixed)
            latest_virtual = latest;
      } while (i < used && spans[i].file == word.file && spans[i].word == word.word);
   }
   free(spans);
   return true;
oom:
   if (failure)
      *failure = (struct lco_ra_interval_failure){.out_of_memory = true};
   free(spans);
   return false;
invalid:
   if (failure)
      *failure = (struct lco_ra_interval_failure){.invalid_home = true, .interval = bad};
   free(spans);
   return false;
}

/* A register that the hardware provides and the shader must not overwrite.
 *
 * Register allocation already refuses to hand these out (lco_ra_init_pools
 * reserves them), so this is a check on everything that runs *after* it: a
 * spill that parks a value in one, a scheduling pass that renames an operand,
 * or a later change to the reservation itself.  Only the compute window is
 * listed: the graphics stages build buffer descriptors in s4-s7 on purpose, so
 * a "never written" rule would be wrong there. */
static bool
lco_ra_verify_hardware_sgpr(const struct lco_program *program, uint32_t reg)
{
   if (!program || program->stage != MESA_SHADER_COMPUTE)
      return false;
   if (reg >= LCO_ABI_CS_KERNARG_SGPR_LO &&
       reg < LCO_ABI_CS_KERNARG_SGPR_LO + 2)
      return true;
   return reg >= LCO_ABI_CS_GROUP_ID_SGPR &&
          reg < LCO_ABI_CS_GROUP_ID_SGPR + LCO_ABI_CS_GROUP_ID_COUNT;
}

static bool
lco_ra_verify_error(char *error, size_t error_size, const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(error, error_size, format, args);
      va_end(args);
   }
   return false;
}

/* Whether a fixed operand names a register the operand's own file can encode.
 * The four files have different selector spaces, and a value that drifted into
 * the wrong one does not fail to encode - the packer's field writer truncates
 * or the selector resolves to another register entirely. */
static bool
lco_ra_verify_selector(const struct lco_program *program,
                       struct lco_index index, const char *role,
                       const char *opcode, size_t block, size_t instr,
                       unsigned slot, char *error, size_t error_size)
{
   if (index.kind != LCO_INDEX_FIXED)
      return true;

   const uint32_t reg = index.value;
   bool ok = true;
   switch (index.reg_class) {
   case LCO_REG_SGPR:
      ok = reg < LCO_ABI_ORDINARY_SGPR_COUNT;
      break;
   case LCO_REG_VGPR:
      ok = reg < lco_vgpr_limit(program);
      break;
   case LCO_REG_LANE_MASK:
      /* A mask value lives in the ordinary scalar file, or in one of the four
       * predicate registers it is installed into (they take a selector of
       * their own, so they are outside the ordinary count). */
      ok = reg < LCO_ABI_ORDINARY_SGPR_COUNT ||
           (reg >= LCO_PREDICATE_BASE && reg < LCO_PREDICATE_END);
      break;
   case LCO_REG_SCC:
      /* One system register, one selector.  Anything else in this class is a
       * value that was never a flag. */
      ok = reg == LCO_SCC_REGISTER;
      break;
   default:
      ok = false;
      break;
   }
   if (ok)
      return true;
   return lco_ra_verify_error(
      error, error_size,
      "%s %u of %s names %s%u, which its register file cannot encode "
      "(block %zu instruction %zu)",
      role, slot, opcode,
      index.reg_class == LCO_REG_VGPR ? "v"
      : index.reg_class == LCO_REG_SCC ? "scc"
                                       : "s",
      reg, block, instr);
}

/* A run of operands the encoder sends as one base register. */
static bool
lco_ra_verify_group(const struct lco_index *operands, unsigned count,
                    unsigned group_size, unsigned group_alignment,
                    const char *role, const char *opcode, size_t block,
                    size_t instr, char *error, size_t error_size)
{
   if (group_size < 2 || group_size > count)
      return true;
   const uint32_t base = operands[0].value;
   const unsigned alignment = group_alignment ? group_alignment : 1;
   if (base % alignment)
      return lco_ra_verify_error(
         error, error_size,
         "%s group of %s starts at %u, which is not %u-aligned "
         "(block %zu instruction %zu)",
         role, opcode, base, alignment, block, instr);
   for (unsigned i = 0; i < group_size; ++i) {
      if (operands[i].kind != LCO_INDEX_FIXED ||
          operands[i].reg_class != operands[0].reg_class)
         return lco_ra_verify_error(
            error, error_size,
            "%s group of %s mixes files at slot %u (kind %d class %d against "
            "kind %d class %d), so it cannot be one window (block %zu "
            "instruction %zu)",
            role, opcode, i, (int)operands[i].kind,
            (int)operands[i].reg_class, (int)operands[0].kind,
            (int)operands[0].reg_class, block, instr);
      if (operands[i].value != base + i)
         return lco_ra_verify_error(
            error, error_size,
            "%s group of %s is not consecutive: slot %u is %u, expected %u "
            "(block %zu instruction %zu)",
            role, opcode, i, operands[i].value, base + i, block, instr);
   }
   return true;
}

bool
lco_ra_verify(const struct lco_program *program, char *error,
              size_t error_size)
{
   if (!program)
      return lco_ra_verify_error(error, error_size, "no program");

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block)
         continue;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr)
            return lco_ra_verify_error(
               error, error_size, "null instruction in block %zu slot %zu", b,
               i);
         if ((unsigned)instr->opcode >= LCO_OPCODE_COUNT)
            return lco_ra_verify_error(
               error, error_size, "opcode %u out of range (block %zu slot %zu)",
               (unsigned)instr->opcode, b, i);
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->num_defs > LCO_MAX_DEFS ||
             instr->num_srcs > LCO_MAX_SRCS)
            return lco_ra_verify_error(
               error, error_size,
               "%s declares %u defs/%u srcs (block %zu instruction %zu)",
               info->name, instr->num_defs, instr->num_srcs, b, i);

         /* 1. The allocator rewrites every temporary in place; one that
          * survived it would reach the encoder as a register number taken from
          * the SSA numbering. */
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index index = instr->srcs[s];
            if (index.kind == LCO_INDEX_TEMP)
               return lco_ra_verify_error(
                  error, error_size,
                  "temporary t%u remains as source %u of %s (block %zu "
                  "instruction %zu)",
                  index.value, s, info->name, b, i);
            if (!lco_ra_verify_selector(program, index, "source", info->name,
                                        b, i, s, error, error_size))
               return false;
         }

         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index index = instr->defs[d];
            if (index.kind == LCO_INDEX_TEMP)
               return lco_ra_verify_error(
                  error, error_size,
                  "temporary t%u remains as definition %u of %s (block %zu "
                  "instruction %zu)",
                  index.value, d, info->name, b, i);
            /* 2. A definition has to name somewhere to write.  The zero
             * constant and a literal are read-only selectors, so a definition
             * that carries one encodes as a write to the zero register or to
             * an immediate field. */
            if (index.kind != LCO_INDEX_FIXED)
               return lco_ra_verify_error(
                  error, error_size,
                  "definition %u of %s is not a register (kind %d class %d "
                  "value %u, block %zu instruction %zu)",
                  d, info->name, (int)index.kind, (int)index.reg_class,
                  index.value, b, i);
            if (!lco_ra_verify_selector(program, index, "definition",
                                        info->name, b, i, d, error,
                                        error_size))
               return false;
            if (index.reg_class == LCO_REG_SGPR &&
                lco_ra_verify_hardware_sgpr(program, index.value))
               return lco_ra_verify_error(
                  error, error_size,
                  "%s defines s%u, which the hardware provides for this stage "
                  "(block %zu instruction %zu)",
                  info->name, index.value, b, i);
         }

         /* 3. A definition group is one aligned window.  A copy pseudo has no
          * encoding and its members are independent by design, so it is
          * exempt, exactly as the allocator exempts it. */
         const bool own_placement = info->two_address_src >= 0 ||
                                    info->is_value_copy ||
                                    info->is_parallel_copy ||
                                    info->is_ssa_parallel_copy;
         if (!own_placement &&
             !lco_ra_verify_group(instr->defs, instr->num_defs,
                                  info->def_group_size,
                                  info->def_group_alignment, "definition",
                                  info->name, b, i, error, error_size))
            return false;

         /* 4. A source group is one aligned window too, but only when every
          * member is a vector register: the scalar descriptor tuples are
          * reserved by the definition side, and a group mixing a scalar with a
          * literal is not a window at all. */
         unsigned src_group = 0;
         if (info->src_group_size >= 2 && info->src_group_size <= instr->num_srcs) {
            bool all_vgpr = true;
            for (unsigned s = 0; s < info->src_group_size; ++s)
               if (instr->srcs[s].kind != LCO_INDEX_FIXED ||
                   instr->srcs[s].reg_class != LCO_REG_VGPR)
                  all_vgpr = false;
            if (all_vgpr)
               src_group = info->src_group_size;
         }
         if (src_group &&
             !lco_ra_verify_group(instr->srcs, instr->num_srcs, src_group,
                                  info->src_group_alignment, "source",
                                  info->name, b, i, error, error_size))
            return false;

         /* 5. A 64-bit source pair is an even-based consecutive pair.  The
          * opcode model says the opcode carries a 64-bit value (has_wide_value,
          * derived in lco_opcodes.py from WIDE_VALUE_FORMATS); the sources are
          * then read as consecutive pairs, with a trailing single source - the
          * count of the mixed form - left alone (RA-006, WP-21). */
         const unsigned wide_pairs =
            info->has_wide_value ? instr->num_srcs / 2 : 0;
         for (unsigned pair = 0; pair < wide_pairs; ++pair) {
            const unsigned s = pair * 2;
            if (s + 1 >= instr->num_srcs)
               break;
            const struct lco_index lo = instr->srcs[s];
            const struct lco_index hi = instr->srcs[s + 1];
            if (lo.kind != LCO_INDEX_FIXED || hi.kind != LCO_INDEX_FIXED ||
                lo.reg_class != LCO_REG_VGPR || hi.reg_class != LCO_REG_VGPR)
               continue;
            if (lo.value % 2 || hi.value != lo.value + 1)
               return lco_ra_verify_error(
                  error, error_size,
                  "%s reads source %u as the low half of a 64-bit pair at v%u, "
                  "which is not an even-based pair (high half v%u, block %zu "
                  "instruction %zu)",
                  info->name, s, lo.value, hi.value, b, i);
         }

         /* 6. The execution-mask selector picks which of p0-p3 gates this
          * instruction, so it has to name one of the four. */
         if (lco_gate_selector(instr) >= LCO_PREDICATE_COUNT)
            return lco_ra_verify_error(
               error, error_size,
               "%s names mask register p%u, but the field selects one of %u "
               "(block %zu instruction %zu)",
               info->name, lco_gate_selector(instr), LCO_PREDICATE_COUNT, b, i);

      }
   }
   return true;
}

/* ---- interference replay ------------------------------------------------ */

/* One definition range, in the linear order the walk uses: a flat instruction
 * ordinal, so two ranges compare without carrying two coordinates. */
struct ra_span {
   uint32_t start;
   uint32_t end;
   uint32_t temp;
   uint32_t reg;
   uint8_t reg_class;
};

static int
ra_span_compare(const void *a, const void *b)
{
   const struct ra_span *l = a, *r = b;
   if (l->reg_class != r->reg_class)
      return (int)l->reg_class - (int)r->reg_class;
   if (l->reg != r->reg)
      return l->reg < r->reg ? -1 : 1;
   if (l->start != r->start)
      return l->start < r->start ? -1 : 1;
   return l->temp < r->temp ? -1 : (l->temp > r->temp);
}

/* A linear overlap between two predicate homes may cover independent
 * CFG arms. Check the competing words backwards from each block's live-out
 * set, observing the write phase before the read phase. */
static bool
predicate_pair_interferes(const struct lco_program *logical, const struct lco_liveness *live,
                          uint32_t a, uint32_t b)
{
   for (size_t k = 0; k < logical->block_count; ++k) {
      bool live_a = lco_liveness_live_out(live, k, a);
      bool live_b = lco_liveness_live_out(live, k, b);
      const struct lco_block *block = logical->blocks[k];
      for (size_t i = block->instruction_count; i-- > 0;) {
         const struct lco_instr *ins = block->instructions[i];
         bool def_a = false, def_b = false;
         for (unsigned j = 0; j < lco_instr_write_count(ins); ++j) {
            struct lco_index op = lco_instr_write_operand(ins, j);
            def_a |= op.kind == LCO_INDEX_TEMP && op.value == a;
            def_b |= op.kind == LCO_INDEX_TEMP && op.value == b;
         }
         if ((def_a || live_a) && (def_b || live_b))
            return true;
         live_a &= !def_a;
         live_b &= !def_b;
         for (unsigned j = 0; j <= ins->num_srcs; ++j) {
            if (j < ins->num_srcs && lco_opcode_infos[ins->opcode].is_phi)
               continue;
            struct lco_index op = j == ins->num_srcs ? ins->gate : ins->srcs[j];
            live_a |= op.kind == LCO_INDEX_TEMP && op.value == a;
            live_b |= op.kind == LCO_INDEX_TEMP && op.value == b;
         }
         if (live_a && live_b)
            return true;
      }
   }
   return false;
}

enum lco_failure_reason
lco_ra_verify_interference(const struct lco_program *program,
                           const struct lco_live_ranges *ranges,
                           const uint32_t *reg_of_temp, uint32_t temp_count,
                           bool strict, unsigned *violations, char *error,
                           size_t error_size)
{
   if (violations)
      *violations = 0;
   if (!program || !ranges || !reg_of_temp) {
      lco_ra_verify_error(error, error_size, "interference replay requires a program, live ranges and an assignment");
      return LCO_FAILURE_INVALID_IR;
   }
   if (!ranges->resolvable) {
      /* lco_liveness.h is explicit that an unresolvable CFG leaves the sets an
       * approximation that "must not be used for correctness decisions", so a
       * replay over them proves nothing.  Returning true here made the check
       * report success for a question it never asked - the exact shape this
       * review exists to remove.  Strict callers are told the program is
       * outside what the analysis can describe; measuring callers get one line
       * and keep going, because a build that cannot decode a CFG is a separate
       * failure the caller already reports. */
      if (strict) {
         lco_ra_verify_error(error, error_size, "interference replay requires a resolvable CFG");
         return LCO_FAILURE_INVALID_IR;
      }
      fprintf(stderr,
              "ra verify: interference replay skipped, the live ranges are not"
              " resolvable\n");
      return LCO_FAILURE_NONE;
   }

   const uint32_t count =
      ranges->temp_count < temp_count ? ranges->temp_count : temp_count;

   uint32_t *block_base = calloc(program->block_count + 1, sizeof(*block_base));
   if (!block_base) {
      lco_ra_verify_error(error, error_size, "out of memory indexing blocks for interference replay");
      return LCO_FAILURE_OUT_OF_MEMORY;
   }
   uint32_t base = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      block_base[b] = base;
      if (program->blocks[b])
         base += (uint32_t)program->blocks[b]->instruction_count;
   }
   block_base[program->block_count] = base;

   size_t span_count = 0, span_capacity = 0;
   struct ra_span *spans = NULL;
   enum lco_failure_reason failure = LCO_FAILURE_NONE;
   for (uint32_t t = 0; failure == LCO_FAILURE_NONE && t < count; ++t) {
      const uint32_t reg = reg_of_temp[t];
      if (reg == UINT32_MAX)
         continue;
      const uint32_t first = ranges->start[t];
      const uint32_t n = ranges->count[t];
      for (uint32_t i = 0; i < n; ++i) {
         const struct lco_live_range *range = &ranges->ranges[first + i];
         /* A definition nothing reads holds no register: it is dead, and the
          * walk is free to have handed its slot out at once. */
         if (!range->has_use || range->use_count == 0)
            continue;
         if (range->start_block >= program->block_count ||
             range->end_block >= program->block_count)
            continue;
         if (span_count == span_capacity) {
            span_capacity = span_capacity ? span_capacity * 2 : 64;
            struct ra_span *grown =
               realloc(spans, span_capacity * sizeof(*spans));
            if (!grown) {
               lco_ra_verify_error(error, error_size, "out of memory growing interference spans");
               failure = LCO_FAILURE_OUT_OF_MEMORY;
               break;
            }
            spans = grown;
         }
         spans[span_count++] = (struct ra_span){
            .start = block_base[range->start_block] + range->start_instr,
            .end = block_base[range->end_block] + range->end_instr,
            .temp = t,
            .reg = reg,
            .reg_class = range->reg_class == LCO_REG_LANE_MASK ? LCO_REG_SGPR : range->reg_class,
         };
      }
   }
   free(block_base);

   if (failure != LCO_FAILURE_NONE || span_count < 2) {
      free(spans);
      return failure;
   }

   qsort(spans, span_count, sizeof(*spans), ra_span_compare);

   struct lco_liveness live = {0};
   unsigned found = 0;
   size_t active = 0;
   for (size_t i = 0; failure == LCO_FAILURE_NONE && i < span_count; ++i) {
      const struct ra_span span = spans[i];
      if (active && (spans[0].reg != span.reg || spans[0].reg_class != span.reg_class))
         active = 0;

      /* Compact the spans still live in this register into the consumed
       * prefix. A short intervening value may end before an older one. */
      size_t kept = 0;
      for (size_t j = 0; j < active; ++j) {
         const struct ra_span open = spans[j];
         if (open.end <= span.start)
            continue;  /* Sources are read before destinations are written. */
         spans[kept++] = open;
         if (open.temp == span.temp)
            continue;
         if (span.reg_class == LCO_REG_SGPR && span.reg >= LCO_PREDICATE_BASE && span.reg < LCO_PREDICATE_END) {
            if (!live.live_out && !lco_liveness_build(program, &live)) {
               lco_ra_verify_error(error, error_size, "out of memory verifying predicate interference");
               failure = LCO_FAILURE_OUT_OF_MEMORY;
               break;
            }
            if (!predicate_pair_interferes(program, &live, open.temp, span.temp))
               continue;
         }
         ++found;
         if (strict) {
            failure = LCO_FAILURE_INVALID_IR;
            lco_ra_verify_error(error, error_size,
                                     "interference: t%u and t%u share %s%u at instruction %u",
                                     open.temp, span.temp, span.reg_class == LCO_REG_VGPR ? "v" : "s",
                                     span.reg, span.start);
            break;
         }
         fprintf(stderr, "lco: t%u and t%u overlap in %s%u at instruction %u\n",
                 open.temp, span.temp, span.reg_class == LCO_REG_VGPR ? "v" : "s",
                 span.reg, span.start);
      }
      spans[kept++] = span;
      active = kept;
   }
   lco_liveness_finish(&live);
   free(spans);
   if (violations)
      *violations = found;
   if (!strict)
      fprintf(stderr, "ra verify: %zu ranges, %u overlapping pair(s)\n",
              span_count, found);
   return failure;
}

static bool
same_word(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.value == b.value &&
          lco_storage_class(a) == lco_storage_class(b);
}

static bool
allocation_operand_matches(struct lco_index logical, struct lco_index physical)
{
   if (logical.reg_class != physical.reg_class || logical.modifiers != physical.modifiers)
      return false;
   if (logical.kind == LCO_INDEX_TEMP)
      return physical.kind == LCO_INDEX_FIXED;
   return logical.kind == physical.kind && logical.value == physical.value;
}

static int
word_definition(const struct lco_instr *instr, struct lco_index word)
{
   const bool flag = word.kind == LCO_INDEX_FIXED && word.reg_class == LCO_REG_SCC;
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
      const struct lco_index dest = lco_instr_write_operand(instr, d);
      if (same_word(dest, word) || (flag && dest.reg_class == LCO_REG_SCC))
         return d;
   }
   if (flag && lco_instr_defines_scc(instr))
      return LCO_MAX_DEFS + 1;
   return -1;
}

/* Sorted by word, block and instruction. Keep the definition ordinal in
 * word_definition(), including its special handling of an implicit SCC write. */
struct word_write {
   uint64_t key;
   size_t block, position;
};

struct writer_index {
   struct word_write *writes;
   size_t count;
};

struct ra_word_replay {
   const struct lco_program *logical, *physical;
   struct lco_cfg cfg;
   uint32_t *pending;
   struct writer_index before, after;
   bool *visited;
};

static uint64_t
word_key(struct lco_index word)
{
   return ((uint64_t)word.kind << 40) | ((uint64_t)lco_storage_class(word) << 32) | word.value;
}

static int
compare_write(const void *a, const void *b)
{
   const struct word_write *x = a, *y = b;
   if (x->key != y->key)
      return x->key < y->key ? -1 : 1;
   if (x->block != y->block)
      return x->block < y->block ? -1 : 1;
   return x->position < y->position ? -1 : x->position > y->position;
}

static bool
index_writes(const struct lco_program *program, struct writer_index *index)
{
   size_t capacity = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         unsigned defs = lco_instr_write_count(ins);
         const size_t max_writes = SIZE_MAX / sizeof(*index->writes);
         if (max_writes - index->count < defs + 1)
            return false;
         const size_t required = index->count + defs + 1;
         if (required > capacity) {
            capacity = MAX2(required, MAX2(32u, MIN2(capacity, max_writes / 2) * 2));
            struct word_write *grown = realloc(index->writes, capacity * sizeof(*grown));
            if (!grown)
               return false;
            index->writes = grown;
         }
         bool flag = lco_instr_defines_scc(ins);
         for (unsigned d = 0; d < defs; ++d) {
            struct lco_index dst = lco_instr_write_operand(ins, d);
            index->writes[index->count++] = (struct word_write){word_key(dst), b, i};
            flag |= dst.reg_class == LCO_REG_SCC;
         }
         if (flag)
            index->writes[index->count++] = (struct word_write){word_key(lco_scc()), b, i};
      }
   }
   if (index->count)
      qsort(index->writes, index->count, sizeof(*index->writes), compare_write);
   return true;
}

/* Return one past the nearest earlier write in this block, or zero. */
static size_t
previous_write(const struct writer_index *index, struct lco_index word, size_t b, size_t end)
{
   if (word.kind == LCO_INDEX_FIXED && word.reg_class == LCO_REG_SCC)
      word = lco_scc();
   const struct word_write limit = {word_key(word), b, end};
   size_t lo = 0, hi = index->count;
   while (lo < hi) {
      size_t mid = lo + (hi - lo) / 2;
      if (compare_write(&index->writes[mid], &limit) < 0)
         lo = mid + 1;
      else
         hi = mid;
   }
   if (!lo)
      return 0;
   const struct word_write *w = &index->writes[lo - 1];
   return w->key == limit.key && w->block == b ? w->position + 1 : 0;
}

/* Check a single read along matched CFG edges. Scanning the two streams in
 * lockstep distinguishes swapped incoming values even when both joins have
 * the same unordered set of writers. Each predecessor exit is visited once.
 * The first scan ends at the use, so a backedge may revisit the whole block. */
static bool
verify_word_read(struct ra_word_replay *r, size_t block, size_t at, unsigned src,
                 struct lco_index expected, struct lco_index actual,
                 char *error, size_t error_size)
{
   size_t b = block, end = at, pending = 0;
   memset(r->visited, 0, r->cfg.block_count * sizeof(*r->visited));
   do {
      bool defined = false;
      while (end > 0) {
         size_t logical_end = previous_write(&r->before, expected, b, end);
         size_t physical_end = previous_write(&r->after, actual, b, end);
         end = MAX2(logical_end, physical_end);
         if (!end)
            break;
         --end;
         const struct lco_instr *old = r->logical->blocks[b]->instructions[end];
         const struct lco_instr *now = r->physical->blocks[b]->instructions[end];
         const int want = word_definition(old, expected);
         const int got = word_definition(now, actual);
         if (want < 0 && got < 0)
            continue;
         if (want == got) {
            defined = true;
            break;
         }
         /* A coalesced word copy can add a second logical name for the
          * physical word while its earlier name is still being read. */
         if (want < 0 && now->opcode == LCO_OPCODE_P_COPY &&
             !lco_gate_selector(now) &&
             !now->srcs[0].modifiers && same_word(now->srcs[0], actual))
            continue;
         return lco_ra_verify_error(error, error_size,
            "block %zu instruction %zu source %u expects %s%u in %s%u: "
            "writer differs at block %zu instruction %zu (%s, logical def %d, physical def %d)",
            block, at, src, expected.kind == LCO_INDEX_TEMP ? "t" : "fixed ",
            expected.value, actual.reg_class == LCO_REG_VGPR ? "v" : "s", actual.value,
            b, end, lco_opcode_infos[old->opcode].name, want, got);
      }
      if (!defined) {
         if (b == 0 && !same_word(expected, actual))
            return lco_ra_verify_error(error, error_size,
               "block %zu instruction %zu source %u expects %s%u in %s%u at entry",
               block, at, src, expected.kind == LCO_INDEX_TEMP ? "t" : "fixed ",
               expected.value, actual.reg_class == LCO_REG_VGPR ? "v" : "s", actual.value);
         for (size_t p = r->cfg.pred_start[b]; p < r->cfg.pred_start[b + 1]; ++p) {
            const uint32_t pred = r->cfg.preds[p];
            if (r->cfg.reachable[pred] && !r->visited[pred]) {
               r->visited[pred] = true;
               r->pending[pending++] = pred;
            }
         }
      }
      if (!pending)
         break;
      b = r->pending[--pending];
      end = r->logical->blocks[b]->instruction_count;
   } while (true);
   return true;
}

static bool
allocation_id_matches(const struct lco_program *physical,
                      struct lco_index before, struct lco_index after)
{
   if (before.value_id == after.value_id)
      return true;
   /* An external MIR snapshot may precede value recording. Check the
    * assigned row against its original virtual word in that case. */
   if (before.value_id || before.kind != LCO_INDEX_TEMP)
      return false;
   const struct lco_value *row = lco_program_value(physical, after.value_id);
   if (row) {
      const unsigned slots = row->components * (row->bits == 64 ? 2u : 1u);
      for (unsigned s = 0; s < slots; ++s)
         if (lco_value_slot(row, s) == before.value)
            return true;
   }
   return false;
}

enum lco_failure_reason
lco_ra_verify_values(const struct lco_program *logical, const struct lco_program *physical,
                     char *error, size_t error_size)
{
   if (!logical || !physical || logical->block_count != physical->block_count) {
      lco_ra_verify_error(error, error_size, "word replay requires matching allocation blocks");
      return LCO_FAILURE_INVALID_IR;
   }
   /* Establish the instruction correspondence before following any edge. */
   for (size_t b = 0; b < logical->block_count; ++b) {
      const struct lco_block *old = logical->blocks[b], *now = physical->blocks[b];
      if (old->instruction_count != now->instruction_count) {
         lco_ra_verify_error(error, error_size, "word replay: block %zu changed size", b);
         return LCO_FAILURE_INVALID_IR;
      }
      for (size_t i = 0; i < old->instruction_count; ++i) {
         const struct lco_instr *a = old->instructions[i], *z = now->instructions[i];
         if (a->opcode != z->opcode || a->num_defs != z->num_defs || a->num_srcs != z->num_srcs) {
            lco_ra_verify_error(error, error_size, "word replay: instruction %zu in block %zu changed", i, b);
            return LCO_FAILURE_INVALID_IR;
         }
         if (a->result_scale != z->result_scale || a->clamp_result != z->clamp_result) {
            lco_ra_verify_error(error, error_size, "word replay: block %zu instruction %zu changed result modifiers", b, i);
            return LCO_FAILURE_INVALID_IR;
         }
         if (!allocation_id_matches(physical, a->gate, z->gate)) {
            lco_ra_verify_error(error, error_size, "word replay: block %zu instruction %zu changed gate value id %u to %u",
                                b, i, a->gate.value_id, z->gate.value_id);
            return LCO_FAILURE_INVALID_IR;
         }
         if (lco_gate_selector(z) >= LCO_PREDICATE_COUNT ||
             (a->gate.kind != LCO_INDEX_TEMP && lco_gate_selector(a) != lco_gate_selector(z))) {
            lco_ra_verify_error(error, error_size,
                                "word replay: block %zu instruction %zu changed execution domain or PJ2", b, i);
            return LCO_FAILURE_INVALID_IR;
         }
         const struct lco_opcode_info *info = &lco_opcode_infos[a->opcode];
         if (!lco_ra_verify_group(z->defs, z->num_defs, info->def_group_size,
                                   lco_operand_group_alignment(logical, a, true),
                                   "definition", info->name, b, i, error, error_size) ||
              !lco_ra_verify_group(z->srcs, z->num_srcs, info->src_group_size,
                                   lco_operand_group_alignment(logical, a, false),
                                   "source", info->name, b, i, error, error_size))
            return LCO_FAILURE_INVALID_IR;
         for (unsigned j = 0; j < a->num_defs + a->num_srcs; ++j) {
            const struct lco_index x = j < a->num_defs ? a->defs[j] : a->srcs[j - a->num_defs];
            const struct lco_index y = j < z->num_defs ? z->defs[j] : z->srcs[j - z->num_defs];
            if (!allocation_id_matches(physical, x, y)) {
               lco_ra_verify_error(error, error_size,
                  "word replay: block %zu instruction %zu operand %u changed value id %u to %u",
                  b, i, j, x.value_id, y.value_id);
               return LCO_FAILURE_INVALID_IR;
            }
            if (!allocation_operand_matches(x, y)) {
               lco_ra_verify_error(error, error_size, "word replay: block %zu instruction %zu operand %u changed class, fixed value or modifier", b, i, j);
               return LCO_FAILURE_INVALID_IR;
            }
         }
      }
   }

   struct ra_word_replay r = { .logical = logical, .physical = physical };
   bool oom = false;
   if (!lco_cfg_build_checked(logical, &r.cfg, &oom, error, error_size))
      return oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
   enum lco_failure_reason failure = LCO_FAILURE_NONE;
   r.pending = calloc(r.cfg.block_count, sizeof(*r.pending));
   r.visited = calloc(r.cfg.block_count, sizeof(*r.visited));
   if (!r.pending || !r.visited || !index_writes(logical, &r.before) || !index_writes(physical, &r.after)) {
      failure = LCO_FAILURE_OUT_OF_MEMORY;
      lco_ra_verify_error(error, error_size, "out of memory replaying allocated words");
   }
   for (size_t b = 0; b < logical->block_count && !failure; ++b) {
      const struct lco_block *block = logical->blocks[b];
      if (!r.cfg.reachable[b])
         continue;
      for (size_t i = 0; i < block->instruction_count && !failure; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_instr *allocated = physical->blocks[b]->instructions[i];
         if (lco_opcode_infos[instr->opcode].is_phi) {
            size_t edges = r.cfg.pred_start[b + 1] - r.cfg.pred_start[b];
            if (!lco_phi_has_inputs(instr, edges) ||
                instr->is_gate_phi != allocated->is_gate_phi ||
                instr->is_coverage_phi != allocated->is_coverage_phi) {
               lco_ra_verify_error(error, error_size, "word replay: invalid phi in block %zu", b);
               failure = LCO_FAILURE_INVALID_IR;
               break;
            }
            for (size_t e = 0; e < edges; ++e) {
               size_t pred = r.cfg.preds[r.cfg.pred_start[b] + e];
               if (!r.cfg.reachable[pred])
                  continue;
               const struct lco_block *before = logical->blocks[pred], *after = physical->blocks[pred];
               struct lco_index expected = lco_phi_input(instr, before, e);
               struct lco_index actual = lco_phi_input(allocated, after, e);
               if (!allocation_operand_matches(expected, actual)) {
                  lco_ra_verify_error(error, error_size, "word replay: phi input %zu on edge %zu -> %zu changed", e, pred, b);
                  failure = LCO_FAILURE_INVALID_IR;
                  break;
               }
               if (expected.kind != LCO_INDEX_CONSTANT &&
                   !verify_word_read(&r, pred, lco_phi_transfer_position(before), e, expected, actual, error, error_size)) {
                  failure = LCO_FAILURE_INVALID_IR;
                  break;
               }
            }
            continue;
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index expected = lco_instr_read_operand(instr, s);
            const struct lco_index actual = lco_instr_read_operand(allocated, s);
            if ((expected.kind == LCO_INDEX_TEMP || expected.kind == LCO_INDEX_FIXED) &&
                !verify_word_read(&r, b, i, s, expected, actual, error, error_size)) {
               failure = LCO_FAILURE_INVALID_IR;
               break;
            }
         }
         if (!failure && lco_instr_accepts_gate(instr)) {
            const struct lco_index expected = instr->gate.kind == LCO_INDEX_UNDEF
               ? lco_predicate(0) : instr->gate;
            const struct lco_index actual = lco_predicate(lco_gate_selector(allocated));
            if (!verify_word_read(&r, b, i, instr->num_srcs, expected, actual, error, error_size))
               failure = LCO_FAILURE_INVALID_IR;
         }
         if (!failure && lco_instr_reads_carry_implicitly(instr) &&
             !verify_word_read(&r, b, i, instr->num_srcs, lco_scc(), lco_scc(), error, error_size))
            failure = LCO_FAILURE_INVALID_IR;
      }
   }
   free(r.before.writes);
   free(r.after.writes);
   free(r.pending);
   free(r.visited);
   lco_cfg_finish(&r.cfg);
   return failure;
}

/* Compare a logical read and its placed word on the same incoming edges.
 * Only scalar identity operations are transparent. Every other producer
 * must match by original instruction and result number in both streams. */
struct gate_query {
   uint32_t block;
   struct lco_index logical, placed;
};

struct gate_replay {
   const struct lco_program *logical, *placed;
   struct lco_cfg cfg;
   struct writer_index before, after;
   struct gate_query *edges;
   size_t capacity;
};

static bool
bitmap_copy(const struct lco_instr *instr, struct lco_index *word)
{
   if (instr->num_defs != 1 || instr->defs[0].reg_class == LCO_REG_VGPR ||
       !instr->num_srcs || instr->srcs[0].modifiers)
      return false;
   if (instr->opcode != LCO_OPCODE_S_MOV_B32 && instr->opcode != LCO_OPCODE_P_COPY &&
       !(instr->opcode == LCO_OPCODE_S_AND_B32 && same_word(instr->srcs[0], instr->srcs[1]) &&
         !instr->srcs[1].modifiers))
      return false;
   *word = instr->srcs[0];
   return true;
}

static enum lco_failure_reason
replay_gate(struct gate_replay *r, unsigned block, size_t logical_end, size_t placed_end,
            struct lco_index logical, struct lco_index placed)
{
   size_t seen = 0, next = 0;
   for (;;) {
      const struct lco_block *a = r->logical->blocks[block], *z = r->placed->blocks[block];
      bool matched = false;
      /* Many launch gates reach block entry with no local writer in either
       * stream. The correspondence of original instructions is checked once
       * per block, including blocks whose gates take this shortcut. */
      if (!previous_write(&r->before, logical, block, logical_end) &&
          !previous_write(&r->after, placed, block, placed_end))
         logical_end = placed_end = 0;
      while (logical_end || placed_end) {
         const struct lco_instr *now = placed_end ? z->instructions[placed_end - 1] : NULL;
         bool take_new = now && (now->mask_origin == 0 || now->mask_origin == logical_end);
         bool take_old = logical_end && (!now || (now->mask_origin && now->mask_origin <= logical_end));
         if (!take_new && !take_old)
            return LCO_FAILURE_INVALID_IR;
         const struct lco_instr *old = take_old ? a->instructions[--logical_end] : NULL;
         if (take_new)
            --placed_end;
         else
            now = NULL;
         int want = old ? word_definition(old, logical) : -1;
         int got = now ? word_definition(now, placed) : -1;
         /* The outer replay checks this instruction's reads independently.
          * Alias folding can turn AND(a, copy_of_a) into AND(a, a) on
          * just one side. Their common producer still defines this result. */
         if (want >= 0 && want == got && old->opcode == now->opcode) {
            matched = true;
            break;
         }
         if (old && want >= 0 && want < old->num_defs && logical.reg_class != LCO_REG_SCC && bitmap_copy(old, &logical))
            want = -1;
         if (now && got >= 0 && got < now->num_defs && placed.reg_class != LCO_REG_SCC && bitmap_copy(now, &placed))
            got = -1;
         if (want >= 0 || got >= 0)
            return LCO_FAILURE_INVALID_IR;
      }
      if (!matched) {
         if (!block && (!same_word(logical, placed) || logical.kind == LCO_INDEX_TEMP))
            return LCO_FAILURE_INVALID_IR;
         for (size_t e = r->cfg.pred_start[block]; e < r->cfg.pred_start[block + 1]; ++e) {
            uint32_t pred = r->cfg.preds[e];
            if (!r->cfg.reachable[pred])
               continue;
            size_t k = 0;
            for (; k < seen; ++k)
               if (r->edges[k].block == pred && same_word(r->edges[k].logical, logical) &&
                   same_word(r->edges[k].placed, placed))
                  break;
            if (k != seen)
               continue;
            if (seen == r->capacity) {
               size_t capacity = MAX2(16, seen * 2);
               struct gate_query *edges = realloc(r->edges, capacity * sizeof(*edges));
               if (!edges)
                  return LCO_FAILURE_OUT_OF_MEMORY;
               r->edges = edges;
               r->capacity = capacity;
            }
            r->edges[seen++] = (struct gate_query){pred, logical, placed};
         }
      }
      if (next == seen)
         return LCO_FAILURE_NONE;
      const struct gate_query edge = r->edges[next++];
      block = edge.block;
      logical = edge.logical;
      placed = edge.placed;
      logical_end = r->logical->blocks[block]->instruction_count;
      placed_end = r->placed->blocks[block]->instruction_count;
   }
}

enum lco_failure_reason
lco_verify_gate_placement(const struct lco_program *logical, const struct lco_program *placed,
                          char *error, size_t error_size)
{
   struct gate_replay r = { .logical = logical, .placed = placed };
   bool oom = false;
   if (placed->block_count != logical->block_count)
      return LCO_FAILURE_INVALID_IR;
   if (!lco_cfg_build_checked(logical, &r.cfg, &oom, error, error_size))
      return oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
   enum lco_failure_reason failure = LCO_FAILURE_NONE;
   if (!index_writes(logical, &r.before) || !index_writes(placed, &r.after)) {
      lco_ra_verify_error(error, error_size, "out of memory indexing predicate writers");
      failure = LCO_FAILURE_OUT_OF_MEMORY;
   }
   for (unsigned b = 0; b < r.cfg.block_count && !failure; ++b) {
      if (!r.cfg.reachable[b])
         continue;
      const struct lco_block *block = placed->blocks[b];
      size_t previous_origin = 0;
      for (size_t i = 0; i < block->instruction_count && !failure; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         if (!ins->mask_origin)
            continue;
         size_t origin = ins->mask_origin - 1;
         if (ins->mask_origin <= previous_origin || origin >= logical->blocks[b]->instruction_count) {
            failure = LCO_FAILURE_INVALID_IR;
            break;
         }
         previous_origin = ins->mask_origin;
         const struct lco_instr *old = logical->blocks[b]->instructions[origin];
         for (unsigned s = 0; s < old->num_srcs + 2u && !failure; ++s) {
            struct lco_index expected, actual;
            if (s == old->num_srcs + 1u) {
               if (!lco_instr_reads_carry_implicitly(old))
                  continue;
               expected = actual = lco_scc();
            } else if (s == old->num_srcs) {
               if (!lco_instr_accepts_gate(old))
                  continue;
               expected = old->gate.kind == LCO_INDEX_UNDEF ? lco_predicate(0) : old->gate;
               actual = ins->gate.kind == LCO_INDEX_UNDEF ? lco_predicate(0) : ins->gate;
            } else {
               expected = old->srcs[s];
               actual = ins->srcs[s];
               if (expected.reg_class != LCO_REG_VGPR && expected.modifiers != actual.modifiers) {
                  failure = LCO_FAILURE_INVALID_IR;
                  lco_ra_verify_error(error, error_size, "predicate replay changed modifier at bb%u:%zu operand %u",
                                      b, i, s);
                  break;
               }
               /* A named SCC word can be parked by SCC allocation after
                * gate placement. Fixed SCC reads already observe hardware. */
               bool physical_flag = actual.kind == LCO_INDEX_FIXED && actual.reg_class == LCO_REG_SCC;
               if (expected.reg_class == LCO_REG_VGPR ||
                   (!physical_flag && !lco_fixed_predicate_bit(actual) && same_word(expected, actual)))
                  continue;
            }
            failure = replay_gate(&r, b, origin, i, expected, actual);
            if (failure)
               lco_ra_verify_error(error, error_size,
                  "predicate replay at bb%u:%zu (%s), operand %u: logical %u, placed %u",
                  b, i, lco_opcode_infos[old->opcode].name, s, expected.value, actual.value);
         }
      }
   }
   lco_cfg_finish(&r.cfg);
   free(r.before.writes);
   free(r.after.writes);
   free(r.edges);
   return failure;
}
