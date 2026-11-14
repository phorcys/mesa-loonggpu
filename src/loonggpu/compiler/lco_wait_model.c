/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_wait_model.h"

#include "lco_cfg.h"
#include "lco_alloc.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void
lco_wait_model_init(struct lco_wait_model *model)
{
   if (model)
      memset(model, 0, sizeof(*model));
}

void
lco_wait_model_producer(struct lco_wait_model *model, uint8_t producer_class)
{
   if (!model)
      return;
   model->pending |= producer_class ? producer_class : 0xf;
}

void
lco_wait_model_producer_format(struct lco_wait_model *model,
                               enum lco_format format)
{
   lco_wait_model_producer(model, lco_check_class_for_format(format));
}

void
lco_wait_model_check(struct lco_wait_model *model, uint8_t domain)
{
   if (!model)
      return;
   model->pending &= (uint8_t)~domain;
}

uint8_t
lco_wait_model_pending(const struct lco_wait_model *model)
{
   return model ? model->pending : 0;
}

bool
lco_wait_model_consumer_ready(const struct lco_wait_model *model,
                              uint8_t producer_class)
{
   if (!model)
      return false;
   const uint8_t cls = producer_class ? producer_class : 0xf;
   return (model->pending & cls) == 0;
}

/* The block check starts from a clean state, so it cannot see a class that a
 * predecessor left dirty.  This program form tracks the set of temporaries
 * whose write is still pending, per block: a consumer is accepted when its own
 * value has been drained on every path into the block.
 *
 * Tracking classes alone is too coarse.  A check after a newer producer does
 * not make an older, already-drained value unsafe, but a class bitmask cannot
 * tell the two apart, so pending is a per-temporary bitset.  A temporary with
 * more than one definition is left unknown (see the class map below): its bit
 * is never set, so it is never reported. */
bool
lco_wait_model_validate_program(const struct lco_program *program,
                                bool *resource_failure, char *error,
                                size_t error_size)
{
   if (!program) {
      if (error && error_size)
         snprintf(error, error_size, "wait model: invalid program");
      return false;
   }
   const uint32_t temps = program->next_temp ? program->next_temp : 1;
   uint8_t *classes = calloc(temps, 1);
   bool *mixed = calloc(temps, sizeof(*mixed));
   bool *seen = calloc(temps, sizeof(*seen));
   if (!classes || !mixed || !seen) {
      free(classes);
      free(mixed);
      free(seen);
      if (resource_failure)
         *resource_failure = true;
      if (error && error_size)
         snprintf(error, error_size, "wait model: out of memory");
      return false;
   }
   /* A temporary may have more than one definition (the de-SSA subset), so a
    * class per temporary is only meaningful when every definition produces
    * that class; a value copy is class-neutral and a producer of another class
    * or an ordinary definition makes the answer unknown.  Treating a mixed
    * temporary as unknown keeps this diagnostic from rejecting valid IR. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->is_value_copy || info->is_parallel_copy ||
             info->is_ssa_parallel_copy)
            continue;
         const uint8_t cls = info->wait_class
                                ? lco_check_class_for_format(info->format)
                                : 0;
         const uint8_t effective = info->wait_class ? (cls ? cls : 0xf) : 0;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temps)
               continue;
            if (!effective) {
               mixed[def.value] = true;
               continue;
            }
            if (seen[def.value] && classes[def.value] != effective)
               mixed[def.value] = true;
            classes[def.value] = effective;
            seen[def.value] = true;
         }
      }
   }
   for (uint32_t t = 0; t < temps; ++t)
      if (mixed[t] || !seen[t])
         classes[t] = 0;
   free(mixed);
   free(seen);

   const size_t words = (temps + 63) / 64;
   uint64_t *out = calloc(program->block_count * words, sizeof(*out));
   uint64_t *cur = calloc(words, sizeof(*cur));
   if (!out || !cur) {
      free(out);
      free(cur);
      free(classes);
      if (resource_failure)
         *resource_failure = true;
      if (error && error_size)
         snprintf(error, error_size, "wait model: out of memory");
      return false;
   }
   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg)) {
      free(out);
      free(cur);
      free(classes);
      if (resource_failure)
         *resource_failure = true;
      if (error && error_size)
         snprintf(error, error_size, "wait model: out of memory");
      return false;
   }
   /* May-pending fixpoint per block.  Adding an incoming pending bit can only
    * add outgoing bits (checks remove a fixed set per temporary), so the
    * iteration terminates on the union of predecessor states. */
   bool changed = true;
   while (changed) {
      changed = false;
      for (size_t b = 0; b < cfg.block_count; ++b) {
         memset(cur, 0, words * sizeof(*cur));
         for (size_t p = cfg.pred_start[b]; p < cfg.pred_start[b + 1]; ++p)
            for (size_t w = 0; w < words; ++w)
               cur[w] |= out[(size_t)cfg.preds[p] * words + w];
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            if (info->format == LCO_FORMAT_CHECK) {
               const uint8_t domain =
                  lco_effective_check_domain(instr->check_domain);
               for (uint32_t t = 0; t < temps; ++t)
                  if (classes[t] & domain)
                     cur[t / 64] &= ~(UINT64_C(1) << (t % 64));
               continue;
            }
            if (!info->wait_class)
               continue;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind == LCO_INDEX_TEMP && def.value < temps &&
                   classes[def.value])
                  cur[def.value / 64] |= UINT64_C(1) << (def.value % 64);
            }
         }
         uint64_t *slot = &out[b * words];
         if (memcmp(slot, cur, words * sizeof(*cur)) != 0) {
            memcpy(slot, cur, words * sizeof(*cur));
            changed = true;
         }
      }
   }
   bool ok = true;
   for (size_t b = 0; ok && b < cfg.block_count; ++b) {
      memset(cur, 0, words * sizeof(*cur));
      for (size_t p = cfg.pred_start[b]; p < cfg.pred_start[b + 1]; ++p)
         for (size_t w = 0; w < words; ++w)
            cur[w] |= out[(size_t)cfg.preds[p] * words + w];
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; ok && i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->format == LCO_FORMAT_CHECK) {
            const uint8_t domain =
               lco_effective_check_domain(instr->check_domain);
            for (uint32_t t = 0; t < temps; ++t)
               if (classes[t] & domain)
                  cur[t / 64] &= ~(UINT64_C(1) << (t % 64));
            continue;
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temps)
               continue;
            if (cur[src.value / 64] & (UINT64_C(1) << (src.value % 64))) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "wait model: block %zu instruction %zu reads t%u "
                           "before a check drains 0x%x",
                           b, i, src.value, classes[src.value]);
               ok = false;
               break;
            }
         }
         if (!ok || !info->wait_class)
            continue;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_TEMP && def.value < temps &&
                classes[def.value])
               cur[def.value / 64] |= UINT64_C(1) << (def.value % 64);
         }
      }
   }
   lco_cfg_finish(&cfg);
   free(out);
   free(cur);
   free(classes);
   return ok;
}

bool
lco_wait_model_validate_block(const struct lco_program *program, size_t block,
                              char *error, size_t error_size)
{
   if (!program || block >= program->block_count) {
      if (error && error_size)
         snprintf(error, error_size, "wait model: invalid block");
      return false;
   }
   uint8_t *classes = calloc(program->next_temp ? program->next_temp : 1, 1);
   if (!classes) {
      if (error && error_size)
         snprintf(error, error_size, "wait model: out of memory");
      return false;
   }
   uint8_t pending = 0;
   const struct lco_block *ir = program->blocks[block];
   for (size_t i = 0; i < ir->instruction_count; ++i) {
      const struct lco_instr *instr = ir->instructions[i];
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      if (info->format == LCO_FORMAT_CHECK) {
         const uint8_t domain = lco_effective_check_domain(instr->check_domain);
         pending &= (uint8_t)~domain;
         continue;
      }
      for (unsigned s = 0; s < instr->num_srcs; ++s) {
         const struct lco_index src = instr->srcs[s];
         if (src.kind != LCO_INDEX_TEMP || src.value >= program->next_temp)
            continue;
         const uint8_t cls = classes[src.value];
         if (cls && (pending & cls)) {
            if (error && error_size)
               snprintf(error, error_size,
                        "wait model: %s reads t%u before a check drains 0x%x",
                        info->name, src.value, cls);
            free(classes);
            return false;
         }
      }
      if (!info->wait_class)
         continue;
      const uint8_t cls = lco_check_class_for_format(info->format);
      const uint8_t effective = cls ? cls : 0xf;
      pending |= effective;
      for (unsigned d = 0; d < instr->num_defs; ++d) {
         const struct lco_index def = instr->defs[d];
         if (def.kind == LCO_INDEX_TEMP && def.value < program->next_temp)
            classes[def.value] = effective;
      }
   }
   free(classes);
   return true;
}

bool
lco_wait_model_compute_cfg(const struct lco_program *program,
                           enum lco_pending_work work, struct lco_block_wait_state **pending)
{
   if (!program || !pending)
      return false;
   *pending = NULL;
   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg))
      return false;

   const size_t count = MAX2(cfg.block_count, 1);
   struct lco_block_wait_state *state = lco_calloc(count, sizeof(*state));
   struct block_transfer {
      uint8_t kill, gen;
   } *blocks = lco_calloc(count, sizeof(*blocks));
   if (!state || !blocks || !cfg.resolvable) {
      lco_free(state);
      lco_free(blocks);
      lco_cfg_finish(&cfg);
      return false;
   }
   for (size_t b = 0; b < cfg.block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            const uint8_t mask = lco_effective_check_domain(instr->check_domain);
            blocks[b].kill |= mask;
            blocks[b].gen &= ~mask;
         } else if (info->wait_class &&
                    (work == LCO_PENDING_ALL || (info->mem_kind & LCO_MEM_WRITE)) &&
                    (work != LCO_PENDING_SPILL_WRITES || instr->is_spill_access)) {
            const uint8_t domain = lco_check_class_for_format(info->format);
            blocks[b].gen |= domain ? domain : 0xf;
         }
      }
   }

   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < cfg.block_count; ++b) {
         if (!cfg.reachable[b])
            continue;
         uint8_t entry = 0;
         for (size_t p = cfg.pred_start[b]; p < cfg.pred_start[b + 1]; ++p)
            entry |= state[cfg.preds[p]].out;
         state[b].in = entry;
         const uint8_t out = (entry & ~blocks[b].kill) | blocks[b].gen;
         changed |= out != state[b].out;
         state[b].out = out;
      }
   } while (changed);
   lco_free(blocks);
   lco_cfg_finish(&cfg);
   *pending = state;
   return true;
}
