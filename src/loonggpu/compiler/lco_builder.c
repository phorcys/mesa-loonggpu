/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_builder.h"
#include "lco_alloc.h"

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
   if (!builder || builder->error != LCO_BUILDER_SUCCESS)
      return NULL;
   if ((unsigned)opcode >= LCO_OPCODE_COUNT)
      return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);

   const struct lco_opcode_info *info = &lco_opcode_infos[opcode];
   if (num_defs != info->num_defs || num_srcs != info->num_srcs ||
       (num_defs && !defs) || (num_srcs && !srcs))
      return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);

   for (unsigned i = 0; i < num_defs; ++i) {
      if (!(info->def_types[i] & lco_index_operand_type(defs[i])) ||
          !lco_index_modifiers_valid(defs[i], true, info->format))
         return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
   }
   for (unsigned i = 0; i < num_srcs; ++i) {
      if (!(info->src_types[i] & lco_index_operand_type(srcs[i])) ||
          !lco_index_modifiers_valid(srcs[i], false, info->format))
         return lco_builder_fail(builder, LCO_BUILDER_INVALID_IR);
   }

   if (builder->block->instruction_count) {
      const struct lco_instr *last =
         builder->block->instructions[builder->block->instruction_count - 1];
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

   if (!lco_block_add_instr(builder->block, instr)) {
      free(instr);
      return lco_builder_fail(builder, LCO_BUILDER_OUT_OF_MEMORY);
   }

   return instr;
}
