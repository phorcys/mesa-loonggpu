/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_passes.h"
#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_pack.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

bool
lco_format_is_lane_alu(enum lco_format format)
{
   if ((unsigned)format >= LCO_FORMAT_COUNT)
      return false;
   return lco_format_is_lane_alu_table[format];
}


static uint8_t
lco_index_uniformity(const struct lco_index *index,
                     const uint8_t *temp_uniformity)
{
   switch (index->kind) {
   case LCO_INDEX_TEMP:
      return index->reg_class == LCO_REG_VGPR
                ? temp_uniformity[index->value]
                : LCO_UNIFORM_YES;
   case LCO_INDEX_FIXED:
      /* A fixed vector register can hold a per-lane value; a fixed scalar
       * register (SGPR/SCC/lane mask) is wave-uniform by construction. */
      return index->reg_class == LCO_REG_VGPR ? LCO_UNIFORM_UNKNOWN
                                              : LCO_UNIFORM_YES;
   case LCO_INDEX_CONSTANT:
      return LCO_UNIFORM_YES;
   default:
      return LCO_UNIFORM_UNKNOWN;
   }
}


/* Prove uniformity so a scalar value never silently becomes "lane 0 of a
 * per-lane vector".  A VGPR is YES only when every vector source it depends
 * on is YES and the opcode is a lane-wise ALU form (or a pure copy); a
 * memory/sampler/atomic/lane-id producer is NO.  The lattice only climbs
 * (UNKNOWN -> YES/NO, NO sticky), so the fixpoint terminates.  Running this
 * before register allocation lets the bit ride on the assigned index through
 * to lco_lower_program. */
bool
lco_program_mark_uniform(struct lco_program *program)
{
   if (!program || !program->next_temp)
      return true;

   uint8_t *temp_uniformity =
      calloc(program->next_temp, sizeof(*temp_uniformity));
   if (!temp_uniformity)
      return false;

   /* Edge copies may assign different uniform words to different lanes of
    * one temporary. A proof for one reaching definition cannot cover another.
    * Keep multi-definition VGPRs unknown until we have an edge-value proof. */
   uint8_t *writers = calloc(program->next_temp, sizeof(*writers));
   if (!writers) {
      free(temp_uniformity);
      return false;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_TEMP && writers[def.value] < 2)
               ++writers[def.value];
         }
      }
   }

   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            uint8_t value = LCO_UNIFORM_YES;
            if (!lco_opcode_infos[instr->opcode].is_value_copy &&
                !lco_format_is_lane_alu(
                   lco_opcode_infos[instr->opcode].format)) {
               value = LCO_UNIFORM_NO;
            } else {
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  /* A mask operand supplies one bit per lane. */
                  if (src.reg_class == LCO_REG_LANE_MASK) {
                     value = LCO_UNIFORM_NO;
                     break;
                  }
                  if (src.reg_class != LCO_REG_VGPR)
                     continue;
                  const uint8_t su = src.kind == LCO_INDEX_TEMP
                                        ? temp_uniformity[src.value]
                                        : lco_index_uniformity(&src,
                                                               temp_uniformity);
                  if (su == LCO_UNIFORM_NO) {
                     value = LCO_UNIFORM_NO;
                     break;
                  }
                  if (su == LCO_UNIFORM_UNKNOWN)
                     value = LCO_UNIFORM_UNKNOWN;
               }
            }
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP || writers[def.value] != 1)
                  continue;
               const uint8_t candidate =
                  def.reg_class == LCO_REG_VGPR ? value : LCO_UNIFORM_YES;
               if (candidate != LCO_UNIFORM_UNKNOWN &&
                   temp_uniformity[def.value] == LCO_UNIFORM_UNKNOWN) {
                  temp_uniformity[def.value] = candidate;
                  changed = true;
               }
            }
         }
      }
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            instr->defs[d].uniformity =
               lco_index_uniformity(&instr->defs[d], temp_uniformity);
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            instr->srcs[s].uniformity =
               lco_index_uniformity(&instr->srcs[s], temp_uniformity);
      }
   }
   free(writers);
   free(temp_uniformity);
   return true;
}


bool
lco_lower_machine_pseudos(struct lco_program *program, char *error, size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         if (instr->opcode == LCO_OPCODE_P_QUAD_PERM ||
             instr->opcode == LCO_OPCODE_P_QUAD_SUB) {
            const bool subtract = instr->opcode == LCO_OPCODE_P_QUAD_SUB;
            const struct lco_index def = instr->defs[0];
            const struct lco_index src = instr->srcs[0];
            const struct lco_index pattern = instr->srcs[subtract ? 2 : 1];
            if (def.kind != LCO_INDEX_FIXED || def.reg_class != LCO_REG_VGPR ||
                src.kind != LCO_INDEX_FIXED || src.reg_class != LCO_REG_VGPR ||
                pattern.kind != LCO_INDEX_CONSTANT || pattern.value > UINT8_MAX) {
               if (error && error_size)
                  snprintf(error, error_size, "invalid physical operands for a quad operation");
               return false;
            }
            struct lco_instr *prefix = lco_instr_create(LCO_OPCODE_PREFIX_TP4);
            if (!prefix || !lco_block_insert_instr_at(block, i, prefix)) {
               free(prefix);
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size, "out of memory lowering a quad operation");
               return false;
            }
            lco_instr_set_src(prefix, 0, lco_constant(0x1fe00 | pattern.value));
            /* On LG200 the TP4-prefixed FP32 subtraction reads src0 from the
             * selected quad lane and src1 from the current lane. Both the
             * subtraction and move inherit the quad operation's predicate. */
            instr->opcode = subtract ? LCO_OPCODE_V_SUB_F32 : LCO_OPCODE_V_MOV_B32;
            instr->num_srcs = subtract ? 2 : 1;
            ++i;
            continue;
         }

         if (instr->opcode == LCO_OPCODE_P_ADDR_ADD) {
            /* lo, hi, carry = base_lo + offset, base_hi + carry.  Both
             * definitions are fixed here, so the pair the allocator placed
             * becomes the two real adds with no copy between them. */
            if (instr->num_defs != 3 || instr->num_srcs != 4 ||
                instr->defs[0].kind != LCO_INDEX_FIXED ||
                instr->defs[1].kind != LCO_INDEX_FIXED ||
                instr->defs[2].kind != LCO_INDEX_FIXED) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "invalid physical operands for p_addr_add");
               return false;
            }
            struct lco_instr *carry_add = lco_instr_create(LCO_OPCODE_V_ADDC_U32);
            if (!carry_add || !lco_block_insert_instr_at(block, i + 1, carry_add)) {
               lco_free(carry_add);
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               if (error && error_size)
                  snprintf(error, error_size, "out of memory lowering p_addr_add");
               return false;
            }
            const struct lco_index lo = instr->defs[0];
            const struct lco_index hi = instr->defs[1];
            const struct lco_index carry = instr->defs[2];
            const struct lco_index add_a = instr->srcs[0];
            const struct lco_index add_b = instr->srcs[1];
            const struct lco_index hi_a = instr->srcs[2];
            const struct lco_index hi_b = instr->srcs[3];
            const struct lco_index gate = instr->gate;
            instr->opcode = LCO_OPCODE_V_ADD_U32;
            instr->num_defs = 2;
            instr->defs[0] = lo;
            instr->defs[1] = carry;
            instr->num_srcs = 2;
            instr->srcs[0] = add_a;
            instr->srcs[1] = add_b;
            carry_add->num_defs = 1;
            carry_add->defs[0] = hi;
            carry_add->num_srcs = 3;
            carry_add->srcs[0] = hi_a;
            carry_add->srcs[1] = hi_b;
            carry_add->srcs[2] = carry;
            carry_add->gate = gate;
            ++i;
            continue;
         }

         if (!info->can_pack) {
            if (error && error_size) {
               snprintf(error, error_size, "%s pseudo was not lowered",
                        info->name);
            }
            return false;
         }
      }
   }

   return true;
}

/* Standalone post-allocation entry, also used by the streamout compiler. */
bool
lco_lower_program(struct lco_program *program, char *error, size_t error_size)
{
   return program && lco_eliminate_ssa(program, error, error_size) &&
          lco_lower_machine_pseudos(program, error, error_size);
}

/* At SSA elimination a physical word may have been reused, a second edge may
 * define it, or the mask in the same PJ2 slot may have changed. A bit here
 * proves equality on lanes selected by that version of a predicate. At a
 * scalar branch the entire wave takes one edge, so intersection requires
 * equality on every incoming path without requiring equal words across paths. */
static bool
implicit_narrowing(const struct lco_instr *instr)
{
   return instr->opcode == LCO_OPCODE_P_COPY && instr->num_srcs == 1 && instr->num_defs == 1 &&
          instr->defs[0].reg_class == LCO_REG_SGPR && instr->srcs[0].reg_class == LCO_REG_VGPR;
}

static size_t
uniform_vector_slot(struct lco_index index, unsigned temps)
{
   if (index.reg_class == LCO_REG_VGPR) {
      if (index.kind == LCO_INDEX_TEMP && index.value < temps)
         return index.value;
      if (index.kind == LCO_INDEX_FIXED && index.value < LCO_FIXED_REGISTER_SLOTS)
         return (size_t)temps + index.value;
   }
   return SIZE_MAX;
}

static bool
uniform_operand(struct lco_index index, unsigned temps, const uint8_t *state, unsigned gate)
{
   if (index.kind == LCO_INDEX_CONSTANT)
      return true;
   if (index.kind != LCO_INDEX_FIXED && index.kind != LCO_INDEX_TEMP)
      return false;
   if (index.reg_class != LCO_REG_VGPR)
      return index.reg_class != LCO_REG_LANE_MASK;
   const size_t slot = uniform_vector_slot(index, temps);
   return slot != SIZE_MAX && (state[slot] & gate);
}

static bool
uniform_block(const struct lco_program *program, size_t block, uint8_t *state,
              size_t words, bool check, char *error, size_t size)
{
   const unsigned temps = program->next_temp;
   const size_t spill_base = (size_t)temps + LCO_FIXED_REGISTER_SLOTS;
   const struct lco_block *b = program->blocks[block];
   for (size_t i = 0; i < b->instruction_count; ++i) {
      const struct lco_instr *instr = b->instructions[i];
      unsigned gate = lco_gate_selector(instr) < LCO_PREDICATE_COUNT ? 1u << lco_gate_selector(instr) : 0;
      if (check && implicit_narrowing(instr) && !uniform_operand(instr->srcs[0], temps, state, gate)) {
         if (error && size)
            snprintf(error, size, "VGPR->SGPR copy at block %zu instruction %zu requires "
                     "a proven uniform source under p%u or explicit first-lane narrowing", block, i, lco_gate_selector(instr));
         return false;
      }

      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      bool uniform = info->is_value_copy || lco_format_is_lane_alu(info->format);
      /* Carry-in and select read a different predicate bit on each lane,
       * even if the bitmap is held in an ordinary SGPR. */
      if (lco_instr_writes_carry(instr) || instr->opcode == LCO_OPCODE_V_SELECT_B32 ||
          info->mem_kind != LCO_MEM_NONE)
         uniform = false;
      for (unsigned s = 0; uniform && s < instr->num_srcs; ++s)
         uniform = uniform_operand(instr->srcs[s], temps, state, gate);

      if (instr->is_spill_access && instr->spill_origin && instr->spill_origin <= temps) {
         uint8_t *saved = &state[spill_base + instr->spill_origin - 1];
         if (instr->opcode == LCO_OPCODE_STORE_SM_B32)
            *saved = uniform_operand(instr->srcs[0], temps, state, gate) ? gate : 0;
         if (instr->opcode == LCO_OPCODE_LOAD_SM_B32 && instr->same_domain_lds_reload)
            uniform = (*saved & gate) != 0;
      }
      uint8_t result[LCO_MAX_DEFS];
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         bool lane_equal = uniform;
         if (info->is_ssa_parallel_copy && d < instr->num_srcs)
            lane_equal = uniform_operand(instr->srcs[d], temps, state, gate);
         result[d] = lane_equal ? gate : 0;
      }
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         size_t slot = uniform_vector_slot(instr->defs[d], temps);
         if (slot != SIZE_MAX)
            state[slot] = result[d];
      }
      /* Final predicate preservation materializes memory clobbers. An
       * explicit install changes which lanes participate in the IR itself. */
      unsigned killed = lco_instr_predicate_writes(instr);
      if (killed)
         for (size_t w = 0; w < words; ++w)
            state[w] &= ~killed;
   }
   return true;
}

bool
lco_check_uniform_copies(struct lco_program *program, char *error, size_t size)
{
   bool needed = false;
   for (size_t b = 0; !needed && b < program->block_count; ++b)
      for (size_t i = 0; !needed && i < program->blocks[b]->instruction_count; ++i)
         needed = implicit_narrowing(program->blocks[b]->instructions[i]);
   if (!needed)
      return true;

   struct lco_cfg cfg = {0};
   bool oom;
   if (!lco_cfg_build_checked(program, &cfg, &oom, error, size)) {
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
      return false;
   }
   const size_t words = 2 * (size_t)program->next_temp + LCO_FIXED_REGISTER_SLOTS;
   uint8_t *out = calloc(cfg.block_count, words);
   uint8_t *state = malloc(words);
   bool ok = out && state;
   if (!ok) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && size)
         snprintf(error, size, "out of memory checking uniform narrowing");
   } else {
      const uint8_t all_gates = (1u << LCO_PREDICATE_COUNT) - 1;
      memset(out, all_gates, cfg.block_count * words);
      bool changed = true;
      for (bool check = false; ok; check = !changed) {
         changed = false;
         for (size_t b = 0; b < cfg.block_count && ok; ++b) {
            memset(state, b && cfg.reachable[b] ? all_gates : 0, words);
            for (size_t p = cfg.pred_start[b]; b && p < cfg.pred_start[b + 1]; ++p) {
               const uint32_t pred = cfg.preds[p];
               if (cfg.reachable[pred])
                  for (size_t w = 0; w < words; ++w)
                     state[w] &= out[pred * words + w];
            }
            ok = uniform_block(program, b, state, words, check, error, size);
            if (!ok)
               program->failure = LCO_FAILURE_INVALID_IR;
            if (!check && memcmp(out + b * words, state, words)) {
               memcpy(out + b * words, state, words);
               changed = true;
            }
         }
         if (check)
            break;
      }
   }
   free(state);
   free(out);
   lco_cfg_finish(&cfg);
   return ok;
}
