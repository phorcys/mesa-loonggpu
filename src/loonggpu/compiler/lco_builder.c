/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_builder.h"
#include "lco_alloc.h"
#include "lco_effects.h"

#include <stdlib.h>

/* The instruction released below came from lco_instr_create, which allocates
 * through the accounted wrappers.  Releasing it with the plain deallocator
 * would leave the accounting with a phantom live block and hide the real
 * leaks. */
#include "lco_alloc_override.h"

static struct lco_instr *
lco_builder_fail(struct lco_builder *builder, enum lco_builder_error error)
{
   if (builder && builder->error == LCO_BUILDER_SUCCESS)
      builder->error = error;
   return NULL;
}

struct lco_builder
lco_builder_init(struct lco_program *program, struct lco_block *block)
{
   struct lco_builder builder = {
      .program = program,
      .block = block,
   };

   if (!program || !block || block->index >= program->block_count ||
       program->blocks[block->index] != block)
      builder.error = LCO_BUILDER_INVALID_IR;

   return builder;
}

struct lco_instr *
lco_builder_insert(struct lco_builder *builder, enum lco_opcode opcode,
                   unsigned num_defs, const struct lco_index *defs,
                   unsigned num_srcs, const struct lco_index *srcs)
{
   const size_t at = builder && builder->block ? builder->block->instruction_count : 0;
   return lco_builder_insert_at(builder, at, opcode, num_defs, defs, num_srcs, srcs);
}

struct lco_instr *
lco_builder_insert_at(struct lco_builder *builder, size_t at, enum lco_opcode opcode,
                      unsigned num_defs, const struct lco_index *defs,
                      unsigned num_srcs, const struct lco_index *srcs)
{
   if (!builder || builder->error != LCO_BUILDER_SUCCESS)
      return NULL;
   if ((unsigned)opcode >= LCO_OPCODE_COUNT)
      return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);

   const struct lco_opcode_info *info = &lco_opcode_infos[opcode];
   const bool valid_src_count = info->is_phi ? num_srcs && num_srcs <= info->num_srcs
                                             : num_srcs == info->num_srcs;
   if (num_defs != info->num_defs || !valid_src_count ||
       (num_defs && !defs) || (num_srcs && !srcs))
      return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);

   /* Two different refusals live in these two loops, and the driver answers
    * them differently (WP-08b):
    *
    *   - an operand that is not an operand at all (undef, unknown class) or a
    *     definition that is a constant - a constant is a value, not a
    *     writable location - is a malformed program: INVALID_IR.
    *   - an operand whose register class or modifier this opcode's format has
    *     no field for (a lane mask where SOP1 takes an SGPR, a VGPR definition
    *     for s_mov_b32, abs on a source of a format without modifiers) is an
    *     encoding limit, not a broken program: UNENCODABLE.
    *
    * Value-range and tuple-width limits are not checked here; they belong to
    * the packer, which already reports LCO_ERROR_UNENCODABLE for them
    * (lco_compile.c, the pack stage). */
   for (unsigned i = 0; i < num_defs; ++i) {
      const uint32_t type = lco_index_operand_type(defs[i]);
      if (!type || defs[i].kind == LCO_INDEX_CONSTANT)
         return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
      if (!(info->def_types[i] & type) ||
          !lco_index_modifiers_valid(defs[i], true, info->format))
         return lco_builder_fail(builder, LCO_BUILDER_UNENCODABLE);
   }
   for (unsigned i = 0; i < num_srcs; ++i) {
      const uint32_t type = lco_index_operand_type(srcs[i]);
      if (!type)
         return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
      if (!(info->src_types[i] & type) ||
          !lco_index_modifiers_valid(srcs[i], false, info->format))
         return lco_builder_fail(builder, LCO_BUILDER_UNENCODABLE);
   }

   if (at > builder->block->instruction_count ||
       (info->is_terminator && at < builder->block->instruction_count))
      return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
   if (at) {
      const struct lco_instr *last = builder->block->instructions[at - 1];
      if (!last || (unsigned)last->opcode >= LCO_OPCODE_COUNT ||
          lco_opcode_infos[last->opcode].is_terminator)
         return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
   }

   /* Attribute the instruction to the selector site, not to this factory. */
   lco_alloc_caller_hint(__builtin_return_address(0));
   struct lco_instr *instr = lco_instr_create(opcode);
   if (!instr)
      return lco_builder_fail(builder, LCO_BUILDER_OUT_OF_MEMORY);

   instr->num_defs = num_defs;
   instr->num_srcs = num_srcs;
   for (unsigned i = 0; i < num_defs; ++i)
      instr->defs[i] = defs[i];
   for (unsigned i = 0; i < num_srcs; ++i)
      instr->srcs[i] = srcs[i];

   if (lco_instr_accepts_gate(instr))
      instr->gate = builder->gate;

   if (!lco_block_insert_instr_at(builder->block, at, instr)) {
      free(instr);
      return lco_builder_fail(builder, LCO_BUILDER_OUT_OF_MEMORY);
   }

   return instr;
}
