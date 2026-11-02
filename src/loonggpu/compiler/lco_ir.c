/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_ir.h"
#include "lco_liveness.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* This TU owns the block/instruction arrays, and other TUs reallocate those
 * same arrays through the accounted wrappers (SSA elimination, RA, lowering).
 * Mixing the two allocators would make the accounting report an outstanding
 * block for every array a wrapper grew. */
#include "lco_alloc_override.h"

void
lco_assert_failed(const char *expression, const char *file, unsigned line,
                  const char *function)
{
   fprintf(stderr, "lco: assertion '%s' failed at %s:%u in %s\n", expression,
           file, line, function);
   abort();
}

static bool
lco_grow_array(void **array, size_t *capacity, size_t element_size,
               size_t required)
{
   if (*capacity >= required)
      return true;

   size_t new_capacity = *capacity ? *capacity : 4;
   while (new_capacity < required) {
      if (new_capacity > SIZE_MAX / 2)
         return false;
      new_capacity *= 2;
   }
   if (element_size && new_capacity > SIZE_MAX / element_size)
      return false;

   void *new_array = realloc(*array, new_capacity * element_size);
   if (!new_array)
      return false;

   *array = new_array;
   *capacity = new_capacity;
   return true;
}

void
lco_program_init(struct lco_program *program, mesa_shader_stage stage)
{
   memset(program, 0, sizeof(*program));
   program->stage = stage;
}

void
lco_program_finish(struct lco_program *program)
{
   if (!program)
      return;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];

      for (size_t i = 0; i < block->instruction_count; ++i)
         free(block->instructions[i]);

      free(block->instructions);
      free(block);
   }

   /* The cached live ranges are owned by the program; dropping them here
    * keeps every caller from having to remember. */
   lco_program_invalidate_live_ranges(program);
   free(program->blocks);
   free(program->values);
   free(program->mask_registers);
   memset(program, 0, sizeof(*program));
}

/* A deep copy of a program.  The allocator rewrites temporary indices to fixed
 * registers in place, so a retry after a failed allocation needs the program as
 * it was before - there is nothing left to spill otherwise.  The copy takes the
 * scalar fields wholesale and rebuilds the arrays the program owns. */
bool
lco_program_clone(const struct lco_program *src, struct lco_program *dst)
{
   if (!src || !dst)
      return false;
   *dst = *src;
   dst->blocks = NULL;
   dst->block_count = 0;
   dst->block_capacity = 0;
   /* The selected values are program metadata (a retry must see the same widths
    * and contiguity); only the arrays are owned, so copy the value table too. */
   dst->values = NULL;
   dst->value_count = 0;
   dst->value_capacity = 0;
   /* The register list belongs to the emission that ran on the original; the
    * copy is an input for a retry, and its own emission fills its own. */
   dst->mask_registers = NULL;
   dst->mask_register_count = 0;
   /* Liveness is a cache the original owns; the copy computes its own. */
   dst->live_ranges = NULL;
   if (src->value_count) {
      dst->values = calloc(src->value_count, sizeof(*dst->values));
      if (!dst->values)
         goto fail;
      memcpy(dst->values, src->values, src->value_count * sizeof(*dst->values));
      dst->value_count = src->value_count;
      dst->value_capacity = src->value_count;
   }
   for (size_t b = 0; b < src->block_count; ++b) {
      const struct lco_block *from = src->blocks[b];
      struct lco_block *to = lco_program_create_block(dst);
      if (!to)
         goto fail;
      to->index = from->index;
      for (size_t i = 0; i < from->instruction_count; ++i) {
         const struct lco_instr *instr = from->instructions[i];
         struct lco_instr *dup = lco_instr_create(instr->opcode);
         if (!dup)
            goto fail;
         *dup = *instr;
         if (!lco_block_add_instr(to, dup)) {
            free(dup);
            goto fail;
         }
      }
   }
   return true;
fail:
   lco_program_finish(dst);
   memset(dst, 0, sizeof(*dst));
   return false;
}

struct lco_block *
lco_program_create_block(struct lco_program *program)
{
   if (!program ||
       !lco_grow_array((void **)&program->blocks, &program->block_capacity,
                       sizeof(*program->blocks), program->block_count + 1))
      return NULL;

   struct lco_block *block = calloc(1, sizeof(*block));
   if (!block)
      return NULL;

   block->index = program->block_count;
   program->blocks[program->block_count++] = block;
   return block;
}

struct lco_instr *
lco_instr_create(enum lco_opcode opcode)
{
   /* A leaked instruction should name the pass that created it, not this
    * factory (the allocator's caller is always here). */
   lco_alloc_caller_hint(__builtin_return_address(0));
   struct lco_instr *instr = calloc(1, sizeof(*instr));
   if (!instr)
      return NULL;

   instr->opcode = opcode;
   instr->dmask = 0xf;
   return instr;
}

bool
lco_block_add_instr(struct lco_block *block, struct lco_instr *instr)
{
   if (!block || !instr ||
       !lco_grow_array((void **)&block->instructions,
                       &block->instruction_capacity,
                       sizeof(*block->instructions),
                       block->instruction_count + 1))
      return false;

   block->instructions[block->instruction_count++] = instr;
   return true;
}

/* Insert/remove at an arbitrary position.  Passes that reorder a block (the
 * exec-mask placement, the scheduler, the wait shuffle) need these: the array
 * is capacity-grown, so a plain memmove would not keep the bookkeeping. */
bool
lco_block_insert_instr_at(struct lco_block *block, size_t at,
                          struct lco_instr *instr)
{
   if (!block || !instr || at > block->instruction_count)
      return false;
   if (!lco_grow_array((void **)&block->instructions,
                       &block->instruction_capacity,
                       sizeof(*block->instructions),
                       block->instruction_count + 1))
      return false;
   memmove(&block->instructions[at + 1], &block->instructions[at],
           (block->instruction_count - at) * sizeof(*block->instructions));
   block->instructions[at] = instr;
   ++block->instruction_count;
   return true;
}

void
lco_block_remove_instr_at(struct lco_block *block, size_t at)
{
   if (!block || at >= block->instruction_count)
      return;
   memmove(&block->instructions[at], &block->instructions[at + 1],
           (block->instruction_count - at - 1) * sizeof(*block->instructions));
   --block->instruction_count;
}

struct lco_index
lco_temp(struct lco_program *program, enum lco_reg_class reg_class)
{
   if (!program || reg_class >= LCO_REG_CLASS_COUNT)
      return (struct lco_index){0};

   if (program->next_temp == UINT32_MAX)
      return (struct lco_index){ .kind = LCO_INDEX_UNDEF };

   return (struct lco_index){
      .kind = LCO_INDEX_TEMP,
      .reg_class = reg_class,
      .uniformity = reg_class == LCO_REG_VGPR ? LCO_UNIFORM_UNKNOWN
                                              : LCO_UNIFORM_YES,
      .value = program->next_temp++,
   };
}

struct lco_index
lco_fixed(enum lco_reg_class reg_class, uint32_t reg)
{
   return (struct lco_index){
      .kind = LCO_INDEX_FIXED,
      .reg_class = reg_class,
      .uniformity = reg_class == LCO_REG_VGPR ? LCO_UNIFORM_UNKNOWN
                                              : LCO_UNIFORM_YES,
      .value = reg,
   };
}

struct lco_index
lco_constant(uint32_t value)
{
   return (struct lco_index){
      .kind = LCO_INDEX_CONSTANT,
      .uniformity = LCO_UNIFORM_YES,
      .value = value,
   };
}

struct lco_index
lco_abs(struct lco_index value)
{
   value.modifiers = LCO_SRC_MOD_ABS;
   return value;
}

struct lco_index
lco_neg(struct lco_index value)
{
   value.modifiers ^= LCO_SRC_MOD_NEG;
   return value;
}

bool
lco_index_modifiers_valid(struct lco_index index, bool definition,
                          enum lco_format format)
{
   if (index.modifiers & ~(LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG))
      return false;
   if (!index.modifiers)
      return true;
   if (definition)
      return false;

   switch (format) {
   case LCO_FORMAT_VOP1:
   case LCO_FORMAT_VOP2:
   case LCO_FORMAT_VOP2_CARRY:
   case LCO_FORMAT_VOP2_CARRY_IN:
   case LCO_FORMAT_VOP2_COMPARE:
   case LCO_FORMAT_VOP3:
   case LCO_FORMAT_VOP3_SELECT:
      return true;
   default:
      return false;
   }
}

bool
lco_decode_vop_base_selector(uint8_t selector,
                             struct lco_vop_base_selector_info *info)
{
   struct lco_vop_base_selector_info decoded;

   if (selector <= 0x65) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_SGPR,
         .value = selector,
      };
   } else if (selector == 0x66) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_ZERO,
      };
   } else if (selector == 0x67) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_ZERO_HI,
      };
   } else if (selector >= LCO_PREDICATE_BASE && selector < LCO_PREDICATE_END) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_LANE_MASK,
         .value = selector - LCO_PREDICATE_BASE,
      };
   } else if (selector == 0x80) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_SCC,
      };
   } else if (selector >= 0xa0 && selector <= 0xdf) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_INTEGER,
         .value = selector - 0x9f,
      };
   } else if (selector >= 0xe0 && selector <= 0xef) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_INTEGER,
         .value = (uint32_t)-(int32_t)(selector - 0xdf),
      };
   } else if (selector >= 0xf0 && selector <= 0xfa) {
      static const uint32_t float_values[] = {
         UINT32_C(0x3f000000), /* 0.5 */
         UINT32_C(0xbf000000), /* -0.5 */
         UINT32_C(0x3f800000), /* 1.0 */
         UINT32_C(0xbf800000), /* -1.0 */
         UINT32_C(0x40000000), /* 2.0 */
         UINT32_C(0xc0000000), /* -2.0 */
         UINT32_C(0x40800000), /* 4.0 */
         UINT32_C(0xc0800000), /* -4.0 */
         UINT32_C(0x40490fdb), /* pi */
         UINT32_C(0x402df854), /* e */
         UINT32_C(0x3e22f983), /* 1 / (2 * pi) */
      };
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_FLOAT,
         .value = float_values[selector - 0xf0],
      };
   } else if ((selector >= 0x68 && selector <= 0x7b) ||
              (selector >= 0x81 && selector <= 0x9f) ||
              (selector >= 0xfb && selector <= 0xfe)) {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_SPECIAL,
         .value = selector,
      };
   } else {
      decoded = (struct lco_vop_base_selector_info){
         .kind = LCO_VOP_BASE_ZERO_ALIAS,
      };
   }

   if (info)
      *info = decoded;
   return true;
}

bool
lco_vop_constant_selector(uint32_t value, uint32_t *selector)
{
   uint32_t encoded;

   if (value == 0)
      encoded = UINT32_C(0x66);
   else if (value <= 64)
      encoded = UINT32_C(0x9f) + value;
   else if ((int32_t)value >= -16 && (int32_t)value <= -1)
      encoded = UINT32_C(0xdf) - (int32_t)value;
   else {
      for (uint32_t candidate = 0xf0; candidate <= 0xfa; ++candidate) {
         struct lco_vop_base_selector_info info;
         lco_decode_vop_base_selector(candidate, &info);
         if (info.value == value) {
            encoded = candidate;
            goto found;
         }
      }
      return false;
   }

found:
   if (selector)
      *selector = encoded;
   return true;
}

bool
lco_vop_register_selector(enum lco_reg_class reg_class, uint32_t reg,
                           uint32_t *selector)
{
   uint32_t encoded;

   if (reg_class == LCO_REG_VGPR && reg <= UINT8_MAX) {
      encoded = UINT32_C(0x100) | reg;
   } else if (reg_class == LCO_REG_SGPR && reg <= UINT8_MAX) {
      struct lco_vop_base_selector_info info;
      lco_decode_vop_base_selector(reg, &info);
      if (info.kind != LCO_VOP_BASE_SGPR)
         return false;
      encoded = reg;
   } else if (reg_class == LCO_REG_LANE_MASK) {
      /* Compare/lane-mask results live in the ordinary SGPR window (the RA
       * lane-mask pool maps there so a compare result of 0 does not clobber
       * the 0x7c predicate/exec-mask space).  The fixed 0x7c-0x7f lane-mask
       * registers (predicate operands, s_wqm exec save) keep their native
       * encoding; every other slot is spelled as the ordinary SGPR selector
       * it physically is.  Only restricting this to s0-s3 would reject the
       * allocations the geometry stage's wider lane-mask window hands out. */
      if (reg >= LCO_PREDICATE_BASE && reg < LCO_PREDICATE_END) {
         encoded = reg;
      } else if (reg <= UINT8_MAX) {
         struct lco_vop_base_selector_info info;
         lco_decode_vop_base_selector(reg, &info);
         if (info.kind != LCO_VOP_BASE_SGPR)
            return false;
         encoded = reg;
      } else {
         return false;
      }
   } else if (reg_class == LCO_REG_SCC && reg == 0x80) {
      encoded = reg;
   } else {
      return false;
   }

   if (selector)
      *selector = encoded;
   return true;
}

uint8_t
lco_index_operand_type(struct lco_index index)
{
   if (index.kind == LCO_INDEX_CONSTANT)
      return LCO_OPERAND_CONSTANT;
   if (index.kind != LCO_INDEX_TEMP && index.kind != LCO_INDEX_FIXED)
      return 0;

   switch (index.reg_class) {
   case LCO_REG_SGPR:
      return LCO_OPERAND_SGPR;
   case LCO_REG_VGPR:
      return LCO_OPERAND_VGPR;
   case LCO_REG_LANE_MASK:
      return LCO_OPERAND_LANE_MASK;
   case LCO_REG_SCC:
      return LCO_OPERAND_SCC;
   default:
      return 0;
   }
}

bool
lco_instr_set_def(struct lco_instr *instr, unsigned index,
                  struct lco_index value)
{
   if (!instr || index >= LCO_MAX_DEFS)
      return false;

   instr->defs[index] = value;
   if (instr->num_defs <= index)
      instr->num_defs = index + 1;
   return true;
}

bool
lco_instr_set_src(struct lco_instr *instr, unsigned index,
                  struct lco_index value)
{
   if (!instr || index >= LCO_MAX_SRCS)
      return false;

   instr->srcs[index] = value;
   if (instr->num_srcs <= index)
      instr->num_srcs = index + 1;
   return true;
}

/* Control-flow query: is \p temp defined on every path into \p block?
 *
 * A walk that visits blocks in index order cannot answer this: a loop header
 * that reads the value its latch and its preheader both write sees a definition
 * only in higher-indexed blocks, although the read is defined on every path.
 *
 * \p cfg is built by the caller when it has several queries to answer; the
 * wrapper below builds one for a single query.  A definition in a block that
 * strictly dominates the queried block is on every path in, which answers the
 * common loop-header question without running the dataflow at all. */
bool
lco_program_temp_defined_on_entry_cfg(const struct lco_cfg *cfg,
                                      const struct lco_program *program,
                                      uint32_t temp, size_t block)
{
   if (!cfg || !program || block >= cfg->block_count || !cfg->resolvable ||
       !cfg->reachable[block])
      return false;

   if (cfg->idom) {
      for (size_t b = 0; b < cfg->block_count; ++b) {
         if (b == block ||
             !lco_cfg_block_defines_temp(program->blocks[b], temp))
            continue;
         if (lco_cfg_dominates(cfg, b, block))
            return true;
      }
   }

   /* A caller that answers several queries (or asks about the same temporary
    * in several blocks) uses the all-blocks form and reads its result; this
    * single answer pays for one dataflow. */
   bool *defined = malloc(cfg->block_count * sizeof(*defined));
   if (!defined)
      return false;
   const bool ok = lco_program_temp_defined_on_entry_all_cfg(cfg, program, temp,
                                                            defined);
   const bool result = ok && defined[block];
   free(defined);
   return result;
}

/* The same must-definition state for every block at once: one dataflow answers
 * every block, so a caller that asks about the same temporary in several blocks
 * does not pay for it repeatedly.  \p defined_out must hold cfg->block_count
 * entries; unreachable blocks get false, matching the single-block query. */
bool
lco_program_temp_defined_on_entry_all_cfg(const struct lco_cfg *cfg,
                                          const struct lco_program *program,
                                          uint32_t temp, bool *defined_out)
{
   if (!cfg || !program || !defined_out || !cfg->resolvable)
      return false;
   const size_t blocks = cfg->block_count;
   bool *defines = calloc(blocks ? blocks : 1, sizeof(*defines));
   bool *undef_in = calloc(blocks ? blocks : 1, sizeof(*undef_in));
   if (!defines || !undef_in) {
      free(defines);
      free(undef_in);
      return false;
   }

   for (size_t b = 0; b < blocks; ++b)
      defines[b] = lco_cfg_block_defines_temp(program->blocks[b], temp);

   /* Forward "must be defined" dataflow from the optimistic all-defined
    * state: a block is entered with the value undefined when some predecessor
    * both ends undefined and does not assign it itself. */
   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         bool undefined = b == 0;
         for (size_t p = cfg->pred_start[b];
              !undefined && p < cfg->pred_start[b + 1]; ++p) {
            const uint32_t pred = cfg->preds[p];
            if (undef_in[pred] && !defines[pred])
               undefined = true;
         }
         if (undefined != undef_in[b]) {
            undef_in[b] = undefined;
            changed = true;
         }
      }
   }

   for (size_t b = 0; b < blocks; ++b)
      defined_out[b] = !undef_in[b] && cfg->reachable[b];
   free(defines);
   free(undef_in);
   return true;
}

bool
lco_program_temp_defined_on_entry(const struct lco_program *program,
                                  uint32_t temp, size_t block)
{
   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      lco_cfg_finish(&cfg);
      return false;
   }
   if (cfg.resolvable)
      lco_cfg_compute_idom(&cfg);
   const bool defined =
      lco_program_temp_defined_on_entry_cfg(&cfg, program, temp, block);
   lco_cfg_finish(&cfg);
   return defined;
}
/* Read a temporary through another one.  The spill stores a victim to LDS at
 * its definition and reloads it into a fresh temporary before each use; that
 * rewrite needs every source that names the victim to name the reload instead.
 * Definitions are left alone on purpose: the victim keeps its single
 * definition, and the reload is a new definition of the fresh temporary.
 *
 * Returns the number of sources rewritten. */
uint16_t
lco_program_create_value(struct lco_program *program,
                         const struct lco_value *value)
{
   if (!program || !value)
      return 0;
   if (program->value_count == UINT16_MAX)
      return 0;
   if (program->value_count == program->value_capacity) {
      size_t capacity = program->value_capacity ? program->value_capacity * 2 : 32;
      struct lco_value *grown =
         realloc(program->values, capacity * sizeof(*grown));
      if (!grown)
         return 0;
      program->values = grown;
      program->value_capacity = capacity;
   }
   program->values[program->value_count] = *value;
   /* Id 0 means "no value", so the first row gets id 1. */
   return (uint16_t)(++program->value_count);
}

const struct lco_value *
lco_program_value(const struct lco_program *program, uint16_t id)
{
   if (!program || id == 0 || id > program->value_count)
      return NULL;
   return &program->values[id - 1];
}

/* The slot a value's component occupies.  A 64-bit component is a pair, so
 * component i owns slots temp[i] and temp[i] + 1. */
uint32_t
lco_value_slot(const struct lco_value *value, unsigned index)
{
   const unsigned per_component = value->bits == 64 ? 2 : 1;
   return (uint32_t)value->temp[index / per_component] + index % per_component;
}

const struct lco_value *
lco_program_value_of_temp(const struct lco_program *program, uint32_t temp)
{
   if (!program)
      return NULL;
   for (size_t i = 0; i < program->value_count; ++i) {
      const struct lco_value *value = &program->values[i];
      const unsigned slots = value->components * (value->bits == 64 ? 2u : 1u);
      for (unsigned s = 0; s < slots; ++s) {
         if (lco_value_slot(value, s) == temp)
            return value;
      }
   }
   return NULL;
}

bool
lco_program_uses_dp4a(const struct lco_program *program)
{
   if (!program)
      return false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         switch (block->instructions[i]->opcode) {
         case LCO_OPCODE_V_DP4A_I8_I8_I32:
         case LCO_OPCODE_V_DP4A_I8_U8_I32:
         case LCO_OPCODE_V_DP4A_U8_I8_I32:
         case LCO_OPCODE_V_DP4A_U8_U8_I32:
            return true;
         default:
            break;
         }
      }
   }
   return false;
}

unsigned
lco_program_replace_temp_uses(struct lco_program *program,
                              struct lco_index from, struct lco_index to)
{
   /* The destination may be a fixed register: rewriting a temporary use into a
    * physical one is how a phi whose every edge copies the same input is
    * coalesced, and the caller owns the class consistency. */
   if (!program || from.kind != LCO_INDEX_TEMP ||
       (to.kind != LCO_INDEX_TEMP && to.kind != LCO_INDEX_FIXED))
      return 0;
   unsigned replaced = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind != LCO_INDEX_TEMP ||
                instr->srcs[s].value != from.value)
               continue;
            /* The modifier and the uniformity bit belong to the operand, not
             * to the register: keep them, exactly like the allocator does. */
            const uint8_t modifiers = instr->srcs[s].modifiers;
            const uint8_t uniformity = instr->srcs[s].uniformity;
            instr->srcs[s] = to;
            instr->srcs[s].modifiers = modifiers;
            instr->srcs[s].uniformity = uniformity;
            ++replaced;
         }
      }
   }
   return replaced;
}

/* The same rewrite for a batch of folds, in one program scan.
 *
 * lco_program_replace_temp_uses() walks the whole program per call, so value
 * numbering - which folds thousands of expressions - pays a full scan per fold.
 *
 * The batched form has to mean exactly what N sequential calls meant, where
 * each call rewrites the program text and later calls see the earlier results.
 * Built in reverse order that falls out: when fold i is recorded, the map
 * already holds the effect of every later fold on its target, and a later fold
 * onto from_i does not disturb it.  "a -> b then b -> c" therefore sends uses
 * of a to c, and "b -> c then a -> b" leaves them at b, like the sequential
 * calls.
 *
 * The assignment copies a whole lco_index, like the per-fold form does: that is
 * what clears the selection-time value_id of a rewritten operand.
 */
unsigned
lco_program_replace_temp_uses_many(struct lco_program *program,
                                   const struct lco_index *from,
                                   const struct lco_index *to, size_t count)
{
   if (!program || !from || !to || !count || !program->next_temp)
      return 0;
   struct lco_replace_map {
      struct lco_index target;   /* value_id stays 0 */
      bool mapped;
   };
   struct lco_replace_map *map = calloc(program->next_temp, sizeof(*map));
   if (!map)
      return 0;
   for (size_t n = count; n-- > 0;) {
      if (from[n].kind != LCO_INDEX_TEMP ||
          (to[n].kind != LCO_INDEX_TEMP && to[n].kind != LCO_INDEX_FIXED) ||
          from[n].value >= program->next_temp)
         continue;
      struct lco_index target = to[n];
      target.value_id = 0;
      target.modifiers = 0;
      target.uniformity = 0;
      if (target.kind == LCO_INDEX_TEMP && target.value < program->next_temp &&
          map[target.value].mapped)
         target = map[target.value].target;
      map[from[n].value].target = target;
      map[from[n].value].mapped = true;
   }
   unsigned replaced = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind != LCO_INDEX_TEMP ||
                instr->srcs[s].value >= program->next_temp)
               continue;
            const struct lco_replace_map entry = map[instr->srcs[s].value];
            if (!entry.mapped)
               continue;
            const uint8_t modifiers = instr->srcs[s].modifiers;
            const uint8_t uniformity = instr->srcs[s].uniformity;
            instr->srcs[s] = entry.target;
            instr->srcs[s].modifiers = modifiers;
            instr->srcs[s].uniformity = uniformity;
            ++replaced;
         }
      }
   }
   free(map);
   return replaced;
}

static bool
lco_temp_flow_branch_target(const struct lco_instr *instr, uint32_t *target)
{
   const unsigned slot = instr->opcode == LCO_OPCODE_B ? 0u : 1u;
   if (instr->num_srcs <= slot)
      return false;
   const struct lco_index src = instr->srcs[slot];
   if (src.kind != LCO_INDEX_CONSTANT)
      return false;
   *target = src.value;
   return true;
}

/* Insert a block at an arbitrary index.  Block indices are branch targets, so
 * every terminator whose target is at or after the insertion point is bumped
 * and every block from the insertion point on is renumbered; the layout order
 * (which is also the fall-through order) changes accordingly.  The new block
 * has no instructions.  Returns NULL on allocation failure. */
struct lco_block *
lco_program_insert_block_at(struct lco_program *program, size_t at)
{
   if (!program || at > program->block_count)
      return NULL;
   if (!lco_grow_array((void **)&program->blocks, &program->block_capacity,
                       sizeof(*program->blocks), program->block_count + 1))
      return NULL;
   struct lco_block *block = calloc(1, sizeof(*block));
   if (!block)
      return NULL;
   memmove(&program->blocks[at + 1], &program->blocks[at],
           (program->block_count - at) * sizeof(*program->blocks));
   program->blocks[at] = block;
   ++program->block_count;
   for (size_t b = at; b < program->block_count; ++b)
      program->blocks[b]->index = (unsigned)b;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *source = program->blocks[b];
      if (source->instruction_count == 0)
         continue;
      struct lco_instr *term = source->instructions[source->instruction_count - 1];
      uint32_t target = 0;
      if (term->opcode != LCO_OPCODE_CB && term->opcode != LCO_OPCODE_CZB &&
          term->opcode != LCO_OPCODE_B)
         continue;
      if (!lco_temp_flow_branch_target(term, &target) || target < at)
         continue;
      const unsigned slot = term->opcode == LCO_OPCODE_B ? 0u : 1u;
      if (term->num_srcs > slot && term->srcs[slot].kind == LCO_INDEX_CONSTANT &&
          term->srcs[slot].value == target)
         ++term->srcs[slot].value;
   }
   return block;
}

/* Split a block at an instruction index: the instructions from `at` on move
 * to a new block inserted right after it, and the original block ends with an
 * unconditional branch to that block.  Entries to the original block are
 * unchanged (they still enter at its first instruction), and the insertion
 * renumbers the later blocks and their branch targets. */
bool
lco_block_split_at(struct lco_program *program, size_t block_index, size_t at,
                   bool *out_of_memory)
{
   if (out_of_memory)
      *out_of_memory = false;
   if (!program || block_index >= program->block_count)
      return false;
   struct lco_block *block = program->blocks[block_index];
   if (at == 0 || at >= block->instruction_count)
      return false;
   struct lco_block *tail =
      lco_program_insert_block_at(program, block_index + 1);
   if (!tail) {
      if (out_of_memory)
         *out_of_memory = true;
      return false;
   }
   const size_t moved = block->instruction_count - at;
   tail->instructions = lco_malloc(moved * sizeof(*tail->instructions));
   if (!tail->instructions) {
      if (out_of_memory)
         *out_of_memory = true;
      return false;
   }
   memcpy(tail->instructions, &block->instructions[at],
          moved * sizeof(*tail->instructions));
   tail->instruction_count = moved;
   tail->instruction_capacity = moved;
   block->instruction_count = at;
   struct lco_instr *branch = lco_instr_create(LCO_OPCODE_B);
   if (!branch) {
      if (out_of_memory)
         *out_of_memory = true;
      return false;
   }
   branch->num_srcs = 1;
   branch->srcs[0] = lco_constant((uint32_t)(block_index + 1));
   if (!lco_block_add_instr(block, branch)) {
      if (out_of_memory)
         *out_of_memory = true;
      return false;
   }
   return true;
}

/* Successors of a block under this compiler's control-flow encoding.  A missing
 * edge is UINT32_MAX; false means an edge could not be decoded, so callers must
 * not treat the result as complete. */
bool
lco_block_successors(const struct lco_program *program, size_t block,
                     uint32_t successors[2])
{
   successors[0] = UINT32_MAX;
   successors[1] = UINT32_MAX;
   if (!program || block >= program->block_count)
      return false;

   const struct lco_block *b = program->blocks[block];
   const struct lco_instr *last =
      b->instruction_count ? b->instructions[b->instruction_count - 1] : NULL;
   /* An opcode outside the table cannot be decoded: report the block as
    * unresolvable instead of indexing lco_opcode_infos out of range (the
    * validator rejects such a program, but this API is also called directly). */
   if (last && (unsigned)last->opcode >= LCO_OPCODE_COUNT)
      return false;
   if (last && lco_opcode_infos[last->opcode].is_terminator) {
      uint32_t target = UINT32_MAX;
      switch (last->opcode) {
      case LCO_OPCODE_EXIT:
         return true;
      case LCO_OPCODE_B:
         if (!lco_temp_flow_branch_target(last, &target) ||
             target >= program->block_count)
            return false;
         successors[0] = target;
         return true;
      case LCO_OPCODE_CB:
      case LCO_OPCODE_CZB:
         if (!lco_temp_flow_branch_target(last, &target) ||
             target >= program->block_count)
            return false;
         successors[0] = target;
         if (block + 1 < program->block_count)
            successors[1] = (uint32_t)(block + 1);
         return true;
      default:
         return false;
      }
   }
   if (block + 1 < program->block_count)
      successors[0] = (uint32_t)(block + 1);
   return true;
}




/* Emit a set of register moves as parallel copies at a position of a block,
 * breaking cycles through a fresh scratch temporary of the same class.
 * Self-copies are dropped.  The caller inserts them where all sources are still
 * live (the merge block's entry); a cycle is broken with one extra move through
 * scratch, so no source is overwritten before it is read.  Files that need this
 * are phi-webs: a definition whose value arrives on several edges must land in
 * one merge register. */
bool
lco_parallel_copy(struct lco_program *program, struct lco_block *block,
                  size_t at, const struct lco_index *dsts,
                  const struct lco_index *srcs, size_t count,
                  struct lco_index scratch, bool *out_of_memory)
{
   if (out_of_memory)
      *out_of_memory = false;
   if (!program || !block || at > block->instruction_count ||
       (count && (!dsts || !srcs)))
      return false;
   if (scratch.kind != LCO_INDEX_TEMP)
      return false;
   bool *done = calloc(count ? count : 1, sizeof(*done));
   struct lco_index *work_dst =
      malloc((count ? count : 1) * sizeof(*work_dst));
   struct lco_index *work_src =
      malloc((count ? count : 1) * sizeof(*work_src));
   if (!done || !work_dst || !work_src) {
      free(done);
      free(work_dst);
      free(work_src);
      if (out_of_memory)
         *out_of_memory = true;
      return false;
   }
   for (size_t i = 0; i < count; ++i) {
      if (dsts[i].kind != LCO_INDEX_TEMP || srcs[i].kind != LCO_INDEX_TEMP ||
          dsts[i].reg_class != scratch.reg_class ||
          srcs[i].reg_class != scratch.reg_class) {
         free(done);
         free(work_dst);
         free(work_src);
         return false;
      }
      work_dst[i] = dsts[i];
      work_src[i] = srcs[i];
   }

   size_t remaining = 0;
   for (size_t i = 0; i < count; ++i) {
      if (work_dst[i].value == work_src[i].value) {
         done[i] = true;
      } else {
         ++remaining;
      }
   }
   size_t emitted = 0;
   while (remaining) {
      size_t pick = SIZE_MAX;
      for (size_t i = 0; i < count && pick == SIZE_MAX; ++i) {
         if (done[i])
            continue;
         /* A copy is safe once no remaining copy still reads its
          * destination: writing it cannot then clobber a value someone else
          * needs.  (Checking whether the source is written by another copy
          * picks the wrong order in a cycle: a=b,b=c,c=a must emit a=b, then
          * b=c, then c=scratch.) */
         bool dest_read = false;
         for (size_t j = 0; j < count && !dest_read; ++j)
            if (!done[j] && j != i &&
                work_src[j].value == work_dst[i].value)
               dest_read = true;
         if (!dest_read)
            pick = i;
      }
      bool through_scratch = false;
      if (pick == SIZE_MAX) {
         through_scratch = true;
         for (size_t i = 0; i < count && pick == SIZE_MAX; ++i)
            if (!done[i])
               pick = i;
      }
      if (pick == SIZE_MAX)
         break;
      if (through_scratch) {
         /* The cycle's destination is about to be overwritten: save its old
          * value in scratch and redirect every pending read of it, then emit
          * the picked move.  Saving the source instead loses the old
          * destination and rotates the cycle wrongly. */
         const struct lco_index saved = work_dst[pick];
         struct lco_instr *save = lco_instr_create(LCO_OPCODE_P_COPY);
         if (!save) {
            free(done);
            free(work_dst);
            free(work_src);
            if (out_of_memory)
               *out_of_memory = true;
            return false;
         }
         save->num_defs = 1;
         save->num_srcs = 1;
         save->defs[0] = scratch;
         save->srcs[0] = saved;
         if (!lco_block_insert_instr_at(block, at + emitted, save)) {
            free(done);
            free(work_dst);
            free(work_src);
            if (out_of_memory)
               *out_of_memory = true;
            return false;
         }
         ++emitted;
         for (size_t j = 0; j < count; ++j)
            if (!done[j] && work_src[j].value == saved.value)
               work_src[j] = scratch;
      }
      struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
      if (!copy) {
         free(done);
         free(work_dst);
         free(work_src);
         if (out_of_memory)
            *out_of_memory = true;
         return false;
      }
      copy->num_defs = 1;
      copy->num_srcs = 1;
      copy->defs[0] = work_dst[pick];
      copy->srcs[0] = work_src[pick];
      if (!lco_block_insert_instr_at(block, at + emitted, copy)) {
         free(done);
         free(work_dst);
         free(work_src);
         if (out_of_memory)
            *out_of_memory = true;
         return false;
      }
      ++emitted;
      done[pick] = true;
      --remaining;
   }
   free(done);
   free(work_dst);
   free(work_src);
   return true;
}

