/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_pack_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

bool
lco_pack_error(char *error, size_t error_size, const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(error, error_size, format, args);
      va_end(args);
   }
   return false;
}

bool
lco_pack_reg(const struct lco_index *index, enum lco_reg_class reg_class,
             uint32_t *reg)
{
   if (index->kind != LCO_INDEX_FIXED || index->reg_class != reg_class ||
       index->modifiers || index->value > UINT8_MAX) {
      return false;
   }
   if (reg_class == LCO_REG_SGPR &&
       index->value >= LCO_ABI_ORDINARY_SGPR_COUNT)
      return false;
   *reg = index->value;
   return true;
}

bool
lco_pack_constant(const struct lco_index *index, uint32_t maximum,
                  uint32_t *value)
{
   if (index->kind != LCO_INDEX_CONSTANT || index->modifiers ||
       index->value > maximum)
      return false;
   *value = index->value;
   return true;
}

bool
lco_pack_branch_offset(const struct lco_index *index, unsigned width,
                       uint64_t *offset)
{
   if (index->kind != LCO_INDEX_CONSTANT || index->modifiers)
      return false;
   /* Layout stores the signed displacement in eight-byte instructions. */
   const int64_t value = (int64_t)(int32_t)index->value;
   const int64_t minimum = -(INT64_C(1) << (width - 1));
   const int64_t maximum = (INT64_C(1) << (width - 1)) - 1;
   if (value < minimum || value > maximum)
      return false;
   *offset = (uint64_t)(uint32_t)value & ((UINT64_C(1) << width) - 1);
   return true;
}

bool
lco_pack_sop_selector(const struct lco_index *index, uint32_t *selector)
{
   if (lco_pack_reg(index, LCO_REG_SGPR, selector))
      return true;
   if (index->kind == LCO_INDEX_CONSTANT && !index->modifiers &&
       lco_vop_constant_selector(index->value, selector))
      return true;
   if (index->kind == LCO_INDEX_FIXED &&
       index->reg_class == LCO_REG_LANE_MASK) {
      /* A compare/lane-mask result is an ordinary scalar register: the
       * allocator's lane-mask pool hands out slots from the bottom of the
       * scalar file (s0-s3 for the non-geometry stages, a wider window for
       * geometry, whose emit path writes fixed low SGPRs).  Only the fixed
       * predicate space 0x7c-0x7f keeps a distinguished encoding; every
       * other lane-mask value is spelled as the ordinary SGPR selector it
       * physically is.  Restricting this to s0-s3 made the packer reject
       * legitimate allocations from the wider geometry window. */
      if (index->value >= LCO_PREDICATE_BASE &&
          index->value < LCO_PREDICATE_END) {
         *selector = index->value;
         return true;
      }
      /* The index still carries the lane-mask class, so spell the ordinary
       * scalar selector out directly instead of recursing into
       * lco_pack_reg(), which would re-check the class and reject it. */
      if (index->value < LCO_ABI_ORDINARY_SGPR_COUNT) {
         *selector = index->value;
         return true;
      }
      return false;
   }
   if (index->kind == LCO_INDEX_FIXED &&
       index->reg_class == LCO_REG_SCC && index->value == LCO_SCC_REGISTER) {
      *selector = index->value;
      return true;
   }
   return false;
}

bool
lco_pack_vop_selector(const struct lco_index *index, uint32_t *selector)
{
   uint32_t base;
   if (index->modifiers & ~(LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG))
      return false;

   if (index->kind == LCO_INDEX_FIXED &&
       lco_vop_register_selector(index->reg_class, index->value, &base)) {
      /* Continue below to apply the source modifier flags. */
   } else if (index->kind == LCO_INDEX_CONSTANT &&
              lco_vop_constant_selector(index->value, &base)) {
      /* Inline constants use the same modifier bits as register sources. */
   } else {
      return false;
   }

   if (index->modifiers & LCO_SRC_MOD_ABS)
      base |= UINT32_C(0x200);
   if (index->modifiers & LCO_SRC_MOD_NEG)
      base |= UINT32_C(0x400);
   *selector = base;
   return true;
}

bool
lco_pack_consecutive(const struct lco_index *indices, unsigned count,
                     enum lco_reg_class reg_class, uint32_t *base)
{
   if (!count || !lco_pack_reg(&indices[0], reg_class, base) ||
       *base + count - 1 > UINT8_MAX)
      return false;

   for (unsigned i = 1; i < count; ++i) {
      uint32_t reg;
      if (!lco_pack_reg(&indices[i], reg_class, &reg) || reg != *base + i)
         return false;
   }
   return true;
}

bool
lco_pack_aligned_consecutive(const struct lco_index *indices, unsigned count,
                             unsigned alignment,
                             enum lco_reg_class reg_class, uint32_t *base)
{
   return alignment && !(alignment & (alignment - 1)) &&
          lco_pack_consecutive(indices, count, reg_class, base) &&
          !(*base % alignment);
}

/* The table-driven field emitter (WP-27 / ENC-003).  Every operand a format
 * writes is one row; this walks the rows, validates the operand through the
 * class the row names and inserts it through the model's field table.  The
 * message names the operand that failed instead of repeating a six-operand
 * diagnostic in every format case. */
/* The operand classes as data: the diagnostic names the class a row asked for,
 * so a format table reads like the field list it is. */
static const char *const lco_pack_operand_names[] = {
   [LCO_PACK_OP_VGPR_D8] = "an 8-bit VGPR definition",
   [LCO_PACK_OP_SGPR_D8] = "an 8-bit SGPR definition",
   [LCO_PACK_OP_LANE_MASK_D8] = "a lane-mask definition",
   [LCO_PACK_OP_SGPR_OR_LANE_MASK_D8] = "a predicate or scalar word",
   [LCO_PACK_OP_VGPR_PAIR_D8] = "an aligned VGPR pair definition",
   [LCO_PACK_OP_VOP_SRC] = "a VOP source",
   [LCO_PACK_OP_VGPR_SRC] = "an 8-bit VGPR source",
   [LCO_PACK_OP_LANE_MASK_SRC] = "a lane-mask source",
   [LCO_PACK_OP_WIDE_SRC] = "a 64-bit source",
   [LCO_PACK_OP_IMM32] = "a 32-bit immediate",
   [LCO_PACK_OP_IMM32_PLAIN] = "a 32-bit immediate",
   [LCO_PACK_OP_IMM12] = "a 12-bit immediate",
   [LCO_PACK_OP_VGPR_RUN] = "a consecutive, aligned VGPR run",
   [LCO_PACK_OP_SGPR_RUN] = "a consecutive, aligned SGPR run",
};

static const char *
lco_pack_operand_name(uint8_t kind)
{
   return kind < ARRAY_SIZE(lco_pack_operand_names) &&
                  lco_pack_operand_names[kind]
             ? lco_pack_operand_names[kind]
             : "an operand";
}

/* Tuple rows (WP-27c): how long the run is and what it must align to.  The
 * row may state the length, or take it from the instruction: a definition row
 * means "as many definitions as the opcode has", a source row "every source"
 * (no table uses the latter yet, and a source row that wants a middle run
 * gives an explicit count and index). */
static unsigned
lco_pack_spec_count(const struct lco_instr *instr,
                    const struct lco_pack_field_spec *spec)
{
   if (spec->count)
      return spec->count;
   if (!spec->count_from_info)
      return 1;
   if (spec->is_def)
      return instr->num_defs;
   const int count = (int)instr->num_srcs + spec->count_delta;
   /* The row's delta can put the run outside the source list on a shorter
    * instruction; a zero length makes the run fail its own check instead of
    * wrapping into a read of unrelated memory (asserts are compiled out in the
    * release build, which is how this crashed once). */
   return count > 0 ? (unsigned)count : 0u;
}

static unsigned
lco_pack_spec_alignment(const struct lco_instr *instr,
                        const struct lco_pack_field_spec *spec)
{
   if (spec->alignment == LCO_PACK_ALIGN_WIDTH) {
      const unsigned count = lco_pack_spec_count(instr, spec);
      return count == 2 || count == 4 ? count : 1;
   }
   return spec->alignment ? spec->alignment
                          : lco_pack_spec_count(instr, spec);
}

static bool
lco_pack_operand_value(const struct lco_instr *instr,
                       const struct lco_pack_field_spec *spec, uint32_t *value)
{
   /* A dynamic slot is relative to the source count.  If it lands outside the
    * list the instruction is shorter than the row expects, which is a normal
    * (if invalid) program: refuse the operand instead of wrapping into a read
    * of unrelated memory. */
   unsigned slot = spec->index;
   if (spec->index_delta) {
      const int dynamic_slot = (int)instr->num_srcs + spec->index_delta;
      if (dynamic_slot < 0 || (unsigned)dynamic_slot >= instr->num_srcs)
         return false;
      slot = (unsigned)dynamic_slot;
   }
   const struct lco_index *index =
      spec->is_def ? &instr->defs[slot] : &instr->srcs[slot];
   switch (spec->kind) {
   case LCO_PACK_OP_VGPR_D8:
   case LCO_PACK_OP_VGPR_SRC:
      return lco_pack_reg(index, LCO_REG_VGPR, value);
   case LCO_PACK_OP_SGPR_D8:
      return lco_pack_reg(index, LCO_REG_SGPR, value);
   case LCO_PACK_OP_LANE_MASK_D8:
   case LCO_PACK_OP_LANE_MASK_SRC:
      return lco_pack_reg(index, LCO_REG_LANE_MASK, value);
   case LCO_PACK_OP_SGPR_OR_LANE_MASK_D8:
      return index->reg_class == LCO_REG_SGPR
                ? lco_pack_reg(index, LCO_REG_SGPR, value)
                : lco_pack_reg(index, LCO_REG_LANE_MASK, value);
   case LCO_PACK_OP_VGPR_PAIR_D8:
      return lco_pack_aligned_consecutive(index, 2, 2, LCO_REG_VGPR, value);
   case LCO_PACK_OP_VOP_SRC:
      return lco_pack_vop_selector(index, value);
   case LCO_PACK_OP_WIDE_SRC:
      return lco_pack_wide_selector(index, value);
   case LCO_PACK_OP_CONSTANT:
      /* No operand: the row's or_bits is the whole value (WP-27c batch 2). */
      *value = 0;
      return true;
   case LCO_PACK_OP_IMM12:
      /* A constant operand that has to fit the twelve-bit offset field. */
      return index->kind == LCO_INDEX_CONSTANT && !index->modifiers &&
             index->value <= 0xfff && (*value = index->value, true);
   case LCO_PACK_OP_SGPR_D4:
      /* One descriptor base register, four-aligned, with room for three more. */
      return lco_pack_reg(index, LCO_REG_SGPR, value) && *value % 4 == 0 &&
             *value <= UINT8_MAX - 3;
   /* A run's consecutiveness and alignment are properties of the register
    * file, so they only mean something once the operand names a physical
    * register.  A temporary's number is an SSA identity and the allocator
    * decides the register later - a table row must not ask for a register-file
    * property the operand cannot have yet.  Taking the value alone is what the
    * hand-written bodies did. */
   case LCO_PACK_OP_VGPR_RUN:
      if (index->kind != LCO_INDEX_FIXED)
         return lco_pack_reg(index, LCO_REG_VGPR, value);
      return lco_pack_aligned_consecutive(index,
                                          lco_pack_spec_count(instr, spec),
                                          lco_pack_spec_alignment(instr, spec),
                                          LCO_REG_VGPR, value);
   case LCO_PACK_OP_SGPR_RUN:
      if (index->kind != LCO_INDEX_FIXED)
         return lco_pack_reg(index, LCO_REG_SGPR, value);
      return lco_pack_aligned_consecutive(index,
                                          lco_pack_spec_count(instr, spec),
                                          lco_pack_spec_alignment(instr, spec),
                                          LCO_REG_SGPR, value);

   case LCO_PACK_OP_IMM32:
      return index->kind == LCO_INDEX_CONSTANT && (*value = index->value, true);
   case LCO_PACK_OP_IMM32_PLAIN:
      return index->kind == LCO_INDEX_CONSTANT && !index->modifiers &&
             (*value = index->value, true);
   default:
      break;
   }
   return false;
}

bool
lco_pack_fields(const struct lco_instr *instr,
                const struct lco_opcode_info *info,
                const struct lco_pack_format_table *table,
                struct lg200_instruction *instruction, char *error,
                size_t error_size)
{
   uint32_t emitted[16] = {0};
   for (unsigned i = 0; i < table->count; ++i) {
      const struct lco_pack_field_spec *spec = &table->fields[i];
      uint32_t value = 0;
      if (!lco_pack_operand_value(instr, spec, &value)) {
         const int dynamic = spec->index_delta
                                 ? (int)instr->num_srcs + spec->index_delta
                                 : -1;
         if (spec->index_delta && (dynamic < 0 || (unsigned)dynamic >= instr->num_srcs))
            return lco_pack_error(error, error_size,
                                  "%s names a %s %d that the instruction does "
                                  "not have",
                                  info->name, spec->is_def ? "definition" : "source",
                                  dynamic);
         const unsigned slot = spec->index_delta ? (unsigned)dynamic : spec->index;
         const struct lco_index *index = spec->is_def ? &instr->defs[slot]
                                                      : &instr->srcs[slot];
         return lco_pack_error(error, error_size,
                               "%s %s %u is not %s (kind %u class %u reg %u)",
                               info->name, spec->is_def ? "definition" : "source",
                               slot, lco_pack_operand_name(spec->kind),
                               (unsigned)index->kind, (unsigned)index->reg_class,
                               index->value);
      }
      if (spec->equals_row) {
         /* Two-address form: this row's register must be the one an earlier
          * row already named (the buffer atomics read and return the same
          * register).  Failing loudly beats packing a tuple the hardware
          * would treat as two different registers. */
         const uint32_t other = emitted[spec->equals_row - 1];
         if (value != other)
            return lco_pack_error(
               error, error_size,
               "%s source %u must name the same register as the definition "
               "(%u vs %u)",
               info->name, spec->index, value, other);
      }
      /* The table only ever records a handful of operands today, but an index
       * past the end used to stop recording silently: a later equals_row would
       * then compare against zero and fail closed with a confusing message
       * instead of naming the row that grew. */
      if (i >= ARRAY_SIZE(emitted))
         return lco_pack_error(error, error_size,
                               "%s has more than %u operands to record",
                               info->name, (unsigned)ARRAY_SIZE(emitted));
      emitted[i] = value;
      if (spec->field == LCO_PACK_NO_FIELD)
         continue;
      value |= spec->or_bits;
      if (lg200_insert_field(info->machine_opcode, spec->field, value, instruction))
         continue;

      if (spec->field == LG200_FIELD_VQ8) {
         if (lco_pack_legacy_buffer_index(info)) {
            instruction->inst_lo |= value << 16;
            continue;
         }
         /* Some atomic rows omit VQ8. Their registered override already
          * supplies the historical 0x66 byte. */
         if (spec->kind == LCO_PACK_OP_CONSTANT &&
             ((lco_pack_overrides[instr->opcode].inst_lo >> 16) & 0xff) == value)
            continue;
      }
      return lco_pack_error(error, error_size,
                            "%s has no reviewed field for operand %u",
                            info->name, spec->index);
   }
   if (table->post)
      table->post(instr, instruction);
   return true;
}

bool
lco_pack_wide_selector(const struct lco_index *indices, uint32_t *selector)
{
   /* A 64-bit source is either an aligned VGPR pair whose base occupies the
    * ordinary selector, or one inline constant replicated across both
    * halves by the hardware. */
   if (lco_pack_aligned_consecutive(indices, 2, 2, LCO_REG_VGPR,
                                    selector)) {
      *selector = UINT32_C(0x100) | *selector;
      return true;
   }
   if (indices[0].kind == LCO_INDEX_CONSTANT &&
       indices[1].kind == LCO_INDEX_CONSTANT &&
       indices[0].value == indices[1].value &&
       !indices[0].modifiers && !indices[1].modifiers &&
       lco_vop_constant_selector(indices[0].value, selector))
      return true;
   return false;
}
