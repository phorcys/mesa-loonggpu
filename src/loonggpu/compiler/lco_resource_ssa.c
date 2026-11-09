/* Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */
#include "lco_resource_ssa.h"
#include "lco_effects.h"
#include "lco_exec_verify.h"

#include <stdlib.h>
#include "lco_alloc_override.h"

void
lco_resource_live_solve(const struct lco_cfg *cfg, struct lco_resource_live *blocks)
{
   bool changed;
   do {
      changed = false;
      for (size_t b = cfg->block_count; b-- > 0;) {
         unsigned out = 0;
         for (unsigned e = 0; e < 2; ++e) {
            const unsigned succ = cfg->succ[e][b];
            if (succ != UINT32_MAX)
               out |= blocks[succ].in;
         }
         const unsigned in = blocks[b].use | (out & ~blocks[b].def);
         changed |= in != blocks[b].in;
         blocks[b].in = in;
         blocks[b].out = out;
      }
   } while (changed);
}

void
lco_fixed_resource_liveness(const struct lco_program *program, const struct lco_cfg *cfg,
                            struct lco_resource_live *blocks)
{
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      blocks[b] = (struct lco_resource_live){0};
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         unsigned reads = lco_instr_predicate_reads(instr) |
                          (lco_instr_reads_fixed_scc(instr) << LCO_RESOURCE_SCC);
         unsigned writes = lco_instr_predicate_writes(instr) |
                           (lco_instr_defines_scc(instr) << LCO_RESOURCE_SCC);
         lco_resource_live_add(&blocks[b], reads, writes);
      }
   }
   lco_resource_live_solve(cfg, blocks);
}

bool
lco_predicate_occupancy(const struct lco_program *program, const struct lco_cfg *cfg, uint8_t *occupied)
{
   struct lco_resource_live *blocks = calloc(cfg->block_count, sizeof(*blocks));
   if (!blocks)
      return false;
   lco_fixed_resource_liveness(program, cfg, blocks);
   size_t p = 0;
   for (size_t b = 0; b < cfg->block_count; ++b)
      p += program->blocks[b]->instruction_count;
   for (size_t b = cfg->block_count; b-- > 0;) {
      unsigned live = blocks[b].out & ((1u << LCO_PREDICATE_COUNT) - 1);
      for (size_t i = program->blocks[b]->instruction_count; i-- > 0;) {
         const struct lco_instr *instr = program->blocks[b]->instructions[i];
         unsigned writes = lco_instr_predicate_writes(instr);
         const unsigned after = live | writes;
         live = (live & ~writes) | lco_instr_predicate_reads(instr);
         /* A fixed destination takes the word at writeback. Its incoming
          * word is occupied at read time only when read or live through. */
         occupied[--p] = (after << 4) | live;
      }
   }
   free(blocks);
   return true;
}

void
lco_resource_ssa_write(const struct lco_instr *instr, size_t definition,
                       size_t versions[LCO_RESOURCE_COUNT])
{
   unsigned writes = lco_instr_predicate_writes(instr);
   while (writes)
      versions[u_bit_scan(&writes)] = definition;
   if (lco_instr_defines_scc(instr))
      versions[LCO_RESOURCE_SCC] = definition;
}

bool
lco_resource_ssa_build(const struct lco_program *program, const struct lco_cfg *cfg,
                       struct lco_resource_ssa *ssa)
{
   ssa->blocks = calloc(cfg->block_count, sizeof(*ssa->blocks));
   if (!ssa->blocks && cfg->block_count)
      return false;

   /* Block parameters have their own names so a backedge cannot turn a
    * join into the last writer encountered in traversal order. */
   const size_t first_parameter = LCO_VERSION_UNDEFINED + 1;
   size_t next = first_parameter + cfg->block_count;
   for (size_t b = 0; b < cfg->block_count; ++b) {
      struct lco_resource_block *block = &ssa->blocks[b];
      const struct lco_block *ir = program->blocks[b];
      block->first_instruction = next;
      for (size_t i = 0; i < ir->instruction_count; ++i)
         lco_resource_ssa_write(ir->instructions[i], next++, block->last_write);
   }

   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < cfg->block_count; ++b) {
         if (!cfg->reachable[b])
            continue;
         struct lco_resource_block *block = &ssa->blocks[b];
         for (unsigned slot = 0; slot < LCO_RESOURCE_COUNT; ++slot) {
            const unsigned bit = 1u << slot;
            bool undefined = b == 0 && slot != 0;
            size_t incoming = LCO_VERSION_UNKNOWN;
            if (b == 0)
               incoming = slot == 0 ? LCO_VERSION_LAUNCH : LCO_VERSION_UNDEFINED;
            for (size_t p = cfg->pred_start[b]; p < cfg->pred_start[b + 1]; ++p) {
               undefined |= (ssa->blocks[cfg->preds[p]].undefined_out & bit) != 0;
               size_t source = ssa->blocks[cfg->preds[p]].out[slot];
               if (source == LCO_VERSION_UNKNOWN)
                  continue;
               if (incoming == LCO_VERSION_UNKNOWN)
                  incoming = source;
               else if (incoming != source)
                  incoming = first_parameter + b;
            }
            const size_t outgoing = block->last_write[slot] ? block->last_write[slot] : incoming;
            if (undefined)
               block->undefined_in |= bit;
            if (undefined && !block->last_write[slot] && !(block->undefined_out & bit)) {
               block->undefined_out |= bit;
               changed = true;
            }
            changed |= block->out[slot] != outgoing;
            block->in[slot] = incoming;
            block->out[slot] = outgoing;
         }
      }
   } while (changed);
   return true;
}

void
lco_resource_ssa_finish(struct lco_resource_ssa *ssa)
{
   free(ssa->blocks);
   ssa->blocks = NULL;
}

static bool
same_word(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class && a.value == b.value;
}

struct exec_block {
   struct lco_index incoming, last, parameter;
};

/* Both the current execution domain and surviving fragment coverage are
 * scalar words. Only execution supplies implicit lane gates. */
static bool
seal_mask_word(struct lco_program *program, const struct lco_cfg *cfg,
               struct lco_index variable, bool execution)
{
   struct exec_block *state = calloc(cfg->block_count, sizeof(*state));
   struct lco_resource_live *live = calloc(cfg->block_count, sizeof(*live));
   const uint32_t original_temps = program->next_temp;
   uint8_t *writers = calloc(original_temps, sizeof(*writers));
   if (!state || !live || !writers)
      goto fail;
   const struct lco_index launch = lco_predicate(0);
   struct lco_index capture = {0};
   unsigned predicate_writes = 0;
   for (size_t b = 0; b < cfg->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         predicate_writes |= lco_instr_predicate_writes(instr);
         if (b == 0 && instr->is_entry_capture && instr->opcode == LCO_OPCODE_S_MOV_B32 &&
             instr->defs[0].kind == LCO_INDEX_TEMP && !instr->srcs[0].modifiers &&
             same_word(instr->srcs[0], launch))
            capture = instr->defs[0];
         for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
            struct lco_index dst = lco_instr_write_operand(instr, d);
            if (dst.kind == LCO_INDEX_TEMP && writers[dst.value] < 2)
               ++writers[dst.value];
         }
      }
   }

   const bool immutable_capture = capture.kind == LCO_INDEX_TEMP &&
                                  writers[capture.value] == 1 && !(predicate_writes & 1);
   for (size_t b = 0; b < cfg->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      struct lco_index word = variable;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (execution && lco_opcode_infos[instr->opcode].is_phi && instr->defs[0].reg_class == LCO_REG_VGPR)
            for (size_t e = cfg->pred_start[b]; e < cfg->pred_start[b + 1]; ++e)
               live[cfg->preds[e]].out = 1;
         bool reads = false;
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (same_word(instr->srcs[s], variable)) {
               unsigned modifiers = instr->srcs[s].modifiers;
               instr->srcs[s] = word;
               instr->srcs[s].modifiers = modifiers;
               reads = true;
            }
         }
         if (same_word(instr->gate, variable) ||
             (execution && lco_instr_accepts_gate(instr) && instr->gate.kind == LCO_INDEX_UNDEF)) {
            instr->gate = word;
            reads = true;
         }
         bool defines = instr->num_defs && same_word(instr->defs[0], variable);
         lco_resource_live_add(&live[b], reads, defines);
         if (!defines)
            continue;
         struct lco_index src = instr->srcs[0];
         if (!execution && instr->is_entry_capture) {
            word = lco_temp(program, LCO_REG_SGPR);
            instr->defs[0] = word;
            program->entry_exec = program->saved_exec = word;
         } else if (instr->opcode == LCO_OPCODE_S_MOV_B32 && src.kind == LCO_INDEX_TEMP &&
             !src.modifiers && !same_word(src, variable) && (src.value >= original_temps || writers[src.value] == 1)) {
            word = src;
            lco_block_remove_instr_at(block, i--);
            free(instr);
         } else {
            /* A fragment's exact side-effect gate is a predicate even if
             * no discard or demote ever redefines launch coverage. */
            const bool predicate = instr->opcode == LCO_OPCODE_S_WQM_B32 ||
               (execution && (program->uses_wqm || program->selection_coverage.kind == LCO_INDEX_TEMP) &&
                (instr->opcode == LCO_OPCODE_S_AND_B32 || instr->opcode == LCO_OPCODE_S_ANDN2_B32));
            word = lco_temp(program, predicate ? LCO_REG_LANE_MASK : LCO_REG_SGPR);
            instr->defs[0] = word;
         }
         state[b].last = word;
      }
   }
   /* Vector data phi transfers will read the predecessor exit. */
   for (size_t b = 0; b < cfg->block_count; ++b)
      if (live[b].out && !live[b].def)
         live[b].use = 1;
   lco_resource_live_solve(cfg, live);

   bool changed;
   do {
      changed = false;
      for (size_t b = 0; b < cfg->block_count; ++b) {
         struct lco_index in = b && cfg->reachable[b] ? (struct lco_index){0} : launch;
         for (size_t e = cfg->pred_start[b]; live[b].in && e < cfg->pred_start[b + 1]; ++e) {
            size_t pred = cfg->preds[e];
            struct lco_index arg = execution ? program->blocks[pred]->exit_gate
                                             : program->blocks[pred]->exit_coverage;
            if (!cfg->reachable[pred] || arg.kind == LCO_INDEX_UNDEF)
               continue;
            if (in.kind == LCO_INDEX_UNDEF)
               in = arg;
            else if (!same_word(in, arg)) {
               /* At a loop header the entry edge may carry launch p0 and
                * the latch its immutable entry capture. Both edges supply
                * the same word, so the capture already dominates this use. */
               if (execution && immutable_capture && b &&
                   ((same_word(in, capture) && same_word(arg, launch)) ||
                    (same_word(in, launch) && same_word(arg, capture)))) {
                  in = capture;
                  continue;
               }
               if (state[b].parameter.kind == LCO_INDEX_UNDEF)
                  state[b].parameter = lco_temp(program, LCO_REG_SGPR);
               in = state[b].parameter;
               break;
            }
         }
         state[b].incoming = in;
         struct lco_index out = live[b].def ? state[b].last : in;
         struct lco_index *exit_word = execution ? &program->blocks[b]->exit_gate
                                                 : &program->blocks[b]->exit_coverage;
         changed |= !same_word(*exit_word, out);
         *exit_word = out;
      }
   } while (changed);

   for (size_t b = 0; b < cfg->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      struct lco_index in = state[b].incoming;
      if (in.kind == LCO_INDEX_TEMP && same_word(in, state[b].parameter)) {
         struct lco_instr *phi = lco_instr_create(LCO_OPCODE_P_PHI);
         if (!phi || !lco_block_insert_instr_at(block, 0, phi)) {
            free(phi);
            goto fail;
         }
         phi->num_defs = 1;
         phi->defs[0] = in;
         phi->is_gate_phi = execution;
         phi->is_coverage_phi = !execution;
         if (!lco_cfg_bind_phi_join(program, cfg, b))
            goto fail;
      }
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (same_word(instr->gate, variable))
            instr->gate = in;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (same_word(instr->srcs[s], variable)) {
               unsigned modifiers = instr->srcs[s].modifiers;
               instr->srcs[s] = in;
               instr->srcs[s].modifiers = modifiers;
            }
      }
   }
   free(writers);
   free(live);
   free(state);
   return true;
fail:
   free(writers);
   free(live);
   free(state);
   return false;
}

bool
lco_seal_exec_ssa(struct lco_program *program, char *error, size_t error_size)
{
   struct lco_cfg cfg = {0};
   bool oom = false;
   if (!lco_cfg_build_checked(program, &cfg, &oom, error, error_size)) {
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
   } else if ((program->selection_coverage.kind == LCO_INDEX_TEMP &&
               !seal_mask_word(program, &cfg, program->selection_coverage, false)) ||
              !seal_mask_word(program, &cfg, program->selection_exec, true)) {
      if (program->failure != LCO_FAILURE_INVALID_IR)
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "%s constructing execution-mask SSA",
                  lco_failure_reason_name(program->failure));
   } else {
      program->selection_coverage = (struct lco_index){0};
      program->selection_exec = (struct lco_index){0};
      program->failure = lco_verify_exec_ssa(program, &cfg, error, error_size);
      program->exec_ssa_sealed = program->failure == LCO_FAILURE_NONE;
   }
   lco_cfg_finish(&cfg);
   return program->failure == LCO_FAILURE_NONE;
}

/* The resource SSA marks slots that lack a definition on at least one
 * incoming path. Before placement a virtual gate has no physical use yet. */
bool
lco_check_predicate_uses(struct lco_program *program, const struct lco_cfg *cfg,
                         bool require_allocated, char *error, size_t error_size)
{
   struct lco_resource_ssa ssa = {0};
   if (!lco_resource_ssa_build(program, cfg, &ssa)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory building predicate SSA");
      return false;
   }
   bool ok = true;
   for (size_t b = 0; ok && b < cfg->block_count; ++b) {
      if (!cfg->reachable[b])
         continue;
      unsigned undefined = ssa.blocks[b].undefined_in;
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const unsigned missing = undefined & lco_instr_predicate_reads(instr);
         if (missing || (require_allocated && lco_gate_selector(instr) >= LCO_PREDICATE_COUNT)) {
            if (error && error_size) {
               if (missing)
                  snprintf(error, error_size, "uninitialized mask p%u at bb%zu instruction %zu",
                           ffs(missing) - 1, b, i);
               else
                  snprintf(error, error_size, "unallocated gate at bb%zu instruction %zu", b, i);
            }
            program->failure = LCO_FAILURE_INVALID_IR;
            ok = false;
            break;
         }
         undefined &= ~lco_instr_predicate_writes(instr);
      }
   }
   lco_resource_ssa_finish(&ssa);
   return ok;
}

bool
lco_verify_predicates(struct lco_program *program, char *error, size_t error_size)
{
   struct lco_cfg cfg = {0};
   bool oom = false;
   bool ok = lco_cfg_build_checked(program, &cfg, &oom, error, error_size);
   if (ok)
      ok = lco_check_predicate_uses(program, &cfg, true, error, error_size);
   else
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
   lco_cfg_finish(&cfg);
   return ok;
}
