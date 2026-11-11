/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_alloc.h"
#include "lco_effects.h"
#include "lco_liveness.h"
#include "lco_passes.h"

static struct lco_index
lco_dce_source(const struct lco_instr *instr, unsigned index)
{
   return index == instr->num_srcs ? instr->gate : instr->srcs[index];
}

static void
lco_compact_block(struct lco_block *block)
{
   size_t write = 0;
   for (size_t read = 0; read < block->instruction_count; ++read) {
      if (block->instructions[read])
         block->instructions[write++] = block->instructions[read];
   }
   block->instruction_count = write;
}

/* These identities are consumed by later lowering passes. */
static bool
lco_instr_keeps_itself(const struct lco_instr *instr)
{
   /* A spill store and the reload that reads it are the IR spill pass's own
    * record of where a value lives; the pass contract checks the pair
    * survived, so it is not dead even when nothing reads the reload. */
   if (instr->is_spill_access || instr->opcode == LCO_OPCODE_P_PHI_GATE)
      return true;
   /* Mask emission consumes the entry capture even without an explicit use. */
   if (instr->is_entry_capture)
      return true;
   return false;
}
bool
lco_dce_program(struct lco_program *program)
{
   if (!lco_program_indices_are_valid(program))
      return false;

   bool *needed = calloc(program->next_temp, sizeof(*needed));
   unsigned *min_use_block =
      calloc(program->next_temp, sizeof(*min_use_block));
   if (program->next_temp && (!needed || !min_use_block)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      free(needed);
      free(min_use_block);
      return false;
   }

   /* Loop back edges read values defined later in linear block order, which
    * the reverse linear walk below cannot see.  Record the earliest block
    * that uses each temporary so such backward-reaching definitions are kept
    * alive. */
   for (unsigned t = 0; t < program->next_temp; ++t)
      min_use_block[t] = UINT32_MAX;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = lco_dce_source(instr, s);
            if (src.kind == LCO_INDEX_TEMP && (unsigned)b < min_use_block[src.value])
               min_use_block[src.value] = (unsigned)b;
         }
      }
   }

   /* A loop latch can live in the block it closes: a while(i++ < n) body both
    * reads the header value and redefines it at the end of the same block, so
    * the definition sits after the read in linear order.  The reverse walk
    * reaches the definition first and finds min_use_block equal to this block,
    * not below it, so the chain would be dropped and the loop counter would
    * never advance.  Mark such temporaries: every definition must survive. */
   bool *backward_use = calloc(program->next_temp, sizeof(*backward_use));
   unsigned *first_use = malloc(program->next_temp * sizeof(*first_use));
   if (program->next_temp && (!backward_use || !first_use)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      free(needed);
      free(min_use_block);
      free(backward_use);
      free(first_use);
      return false;
   }
   for (unsigned t = 0; t < program->next_temp; ++t)
      first_use[t] = UINT32_MAX;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = lco_dce_source(instr, s);
            if (src.kind == LCO_INDEX_TEMP && first_use[src.value] == UINT32_MAX)
               first_use[src.value] = (unsigned)i;
         }
      }
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
            const struct lco_index def = lco_instr_write_operand(instr, d);
            if (def.kind == LCO_INDEX_TEMP &&
                first_use[def.value] < (unsigned)i)
               backward_use[def.value] = true;
         }
      }
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = lco_dce_source(instr, s);
            if (src.kind == LCO_INDEX_TEMP)
               first_use[src.value] = UINT32_MAX;
         }
      }
   }

   for (size_t b = program->block_count; b-- > 0;) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         bool keep = info->is_phi || lco_instr_has_external_effect(instr) || lco_instr_keeps_itself(instr) ||
                     lco_instr_defines_scc(instr);

         for (unsigned d = 0; !keep && d < lco_instr_write_count(instr); ++d) {
            const struct lco_index def = lco_instr_write_operand(instr, d);
            /* Without CFG liveness, preserve every architectural SCC write. */
            if (def.kind != LCO_INDEX_TEMP || def.reg_class == LCO_REG_SCC ||
                needed[def.value] || min_use_block[def.value] < b ||
                backward_use[def.value])
               keep = true;
         }

         if (keep) {
            for (unsigned s = 0; s <= instr->num_srcs; ++s) {
               const struct lco_index src = lco_dce_source(instr, s);
               if (src.kind == LCO_INDEX_TEMP)
                  needed[src.value] = true;
            }
         } else {
            lco_free(instr);
            block->instructions[i] = NULL;
         }
      }
      lco_compact_block(block);
   }

   free(needed);
   free(min_use_block);
   free(backward_use);
   free(first_use);
   return true;
}


static bool
lco_dce_bit_test(const uint64_t *bits, uint32_t bit)
{
   return (bits[bit / 64] >> (bit % 64)) & 1;
}

static void
lco_dce_bit_clear(uint64_t *bits, uint32_t bit)
{
   bits[bit / 64] &= ~(UINT64_C(1) << (bit % 64));
}

static void
lco_dce_bit_set(uint64_t *bits, uint32_t bit)
{
   bits[bit / 64] |= UINT64_C(1) << (bit % 64);
}

/* CFG-liveness dead-code elimination.
 *
 * Same transformation as lco_dce_program, but with one live_out set per block
 * instead of the per-temporary linear approximations: walking a block
 * backwards from its live-out set, an instruction is dead when none of its
 * definitions is live and the opcode is eliminable.  Fixed predicate writes,
 * SCC definitions, non-temporary definitions and non-eliminable opcodes are
 * always kept. */
bool
lco_dce_liveness_program(struct lco_program *program)
{
   if (!lco_program_indices_are_valid(program))
      return false;

   struct lco_liveness live;
   if (!lco_liveness_build(program, &live)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (!live.resolvable) {
      /* The successor decoder could not describe an edge.  Fall back to the
       * conservative linear pass rather than guessing here. */
      lco_liveness_finish(&live);
      return lco_dce_program(program);
   }
   if (!live.temp_count) {
      lco_liveness_finish(&live);
      return true;
   }

   /* Copy the live-out bitset once per block: the backward walk then tests
    * bits locally instead of querying liveness for every temporary. */
   uint64_t *live_now = calloc(live.words, sizeof(*live_now));
   if (!live_now) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      lco_liveness_finish(&live);
      return false;
   }

   for (size_t b = program->block_count; b-- > 0;) {
      struct lco_block *block = program->blocks[b];
      bool scc_live = live.resources[b].out & (1u << LCO_RESOURCE_SCC);
      memcpy(live_now, live.live_out + b * live.words,
             live.words * sizeof(*live_now));

      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         const bool defines_scc = lco_instr_defines_scc(instr);
         bool keep = info->is_phi || lco_instr_has_external_effect(instr) || lco_instr_keeps_itself(instr) ||
                     (defines_scc && scc_live);

         for (unsigned d = 0; !keep && d < lco_instr_write_count(instr); ++d) {
            const struct lco_index def = lco_instr_write_operand(instr, d);
            /* Explicit temporaries and the architectural SCC result have
             * independent consumers. Fixed destinations remain observable. */
            if (def.kind != LCO_INDEX_TEMP ||
                (def.value < live.temp_count &&
                 lco_dce_bit_test(live_now, def.value)))
               keep = true;
         }

         if (keep) {
            scc_live = lco_instr_reads_scc(instr) || (scc_live && !defines_scc);
            /* Definitions kill, then sources generate: a two-address source
             * reads the value the instruction is about to overwrite. */
            for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
               const struct lco_index def = lco_instr_write_operand(instr, d);
               if (def.kind == LCO_INDEX_TEMP && def.value < live.temp_count &&
                   !lco_instr_may_write_partial(instr, def))
                  lco_dce_bit_clear(live_now, def.value);
            }
            for (unsigned s = info->is_phi ? instr->num_srcs : 0; s <= instr->num_srcs; ++s) {
               const struct lco_index src = lco_dce_source(instr, s);
               if (src.kind == LCO_INDEX_TEMP && src.value < live.temp_count)
                  lco_dce_bit_set(live_now, src.value);
            }
         } else {
            lco_free(instr);
            block->instructions[i] = NULL;
         }
      }
      lco_compact_block(block);
   }

   free(live_now);
   lco_liveness_finish(&live);
   return true;
}
