/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#include "lco_pack_internal.h"

#include "lco_flags.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

/* CHECK uses INST_LO[3:0]: scalar/kernel=1, vector memory=2, vector
 * store=4, shared memory=8.  An unassigned IR domain uses the full mask (15);
 * wait placement may narrow it when every pending producer has a known class.
 * SIO/emit producers retain the full mask because their individual domain is
 * not established.  See u-l-i-g docs/gpu/isa/family-control.md, Ordering.
 *
 * CHECK orders previously issued work, including work in a narrowed region;
 * it is neither a lane rendezvous nor a host fence.  Moving it before the
 * region cannot order operations issued inside that region.
 *
 * LOONG_CHECK_DOMAIN overrides only the unassigned-domain fallback, not an
 * explicit domain selected by wait placement.  It is a diagnostic raw-bit
 * override; zero has no established producer contract.
 */
uint32_t
lco_check_domain(void)
{
   /* Read the switch through the flags table and do not cache it: lco_flags.h
    * promises the environment is re-read between compilations, and tests and
    * probes toggle LOONG_CHECK_DOMAIN in one process.  A static cache also let
    * concurrent pipeline creation read one thread's value in another. */
   const char *env = lco_flag_value(LCO_FLAG_CHECK_DOMAIN);
   return env ? (uint32_t)(strtoul(env, NULL, 0) & 0xf) : UINT32_C(0xf);
}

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
   /* Layout stores the signed byte offset truncated to 32 bits. */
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
       index->reg_class == LCO_REG_SCC && index->value == 0x80) {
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
