/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Lowering phis.
 *
 * A phi is a definition whose sources belong to different CFG edges: the value
 * written into the phi's temporary is the source of the edge the block was
 * entered through. Edge preparation gives data phis dedicated transfer sites.
 * After allocation the physical moves on each edge are resolved together.
 *
 * The selector publishes operands in initial CFG predecessor order. Preparation
 * binds each incoming branch arm to that operand. A split or inverted branch
 * carries the binding through to the new predecessor of the join.
 *
 * A swap needs a scratch: with x = phi(y) and y = phi(x) on the same edge, the
 * copies have to read both sources before writing either destination.  The pass
 * detects that shape once per block and copies through a temporary instead. */

#include "lco_builder.h"
#include "util/bitset.h"
#include "lco_cfg.h"
#include "lco_liveness.h"
#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_passes.h"

#include <stdlib.h>

#include "lco_alloc_override.h"

static bool
same_temp(struct lco_index src, struct lco_index dst)
{
   return src.kind == LCO_INDEX_TEMP && src.value == dst.value &&
          src.reg_class == dst.reg_class && !src.modifiers;
}

/* Read incoming values before writing any destination which supplies another
 * phi on the same edge. This includes dependencies between scalar and vector
 * copies, between different parallel-copy groups, and between 64-bit pairs. */
bool
lco_emit_phi_transfers(struct lco_builder *builder, size_t at,
                       struct lco_phi_transfer *moves, unsigned count)
{
   if (!count)
      return true;
   struct lco_program *program = builder->program;
   const size_t temp_count = program->next_temp;
   BITSET_WORD *written = calloc(BITSET_WORDS(temp_count), sizeof(*written));
   if (!written) {
      builder->error = LCO_BUILDER_OUT_OF_MEMORY;
      return false;
   }

   unsigned active = 0;
   for (unsigned i = 0; i < count; ++i) {
      const struct lco_phi_transfer move = moves[i];
      bool identity = true;
      for (unsigned w = 0; w < move.words; ++w) {
         if (move.dst[w].kind != LCO_INDEX_TEMP || move.dst[w].value >= temp_count) {
            builder->error = LCO_BUILDER_INVALID_IR;
            free(written);
            return false;
         }
         if (!same_temp(move.src[w], move.dst[w])) {
            identity = false;
            BITSET_SET(written, move.dst[w].value);
         }
      }
      if (!identity)
         moves[active++] = move;
   }

   uint32_t bundle = 0;
   for (unsigned i = 0; i < active; ++i) {
      for (unsigned w = 0; w < moves[i].words; ++w) {
         struct lco_index *src = &moves[i].src[w];
         if (src->kind != LCO_INDEX_TEMP || src->value >= temp_count ||
             !BITSET_TEST(written, src->value))
            continue;
         const struct lco_index saved = lco_temp(program, src->reg_class);
         struct lco_instr *read = lco_builder_insert_at(builder, at++, LCO_OPCODE_P_COPY,
                                                        1, &saved, 1, src);
         if (!read) {
            free(written);
            return false;
         }
         if (!bundle)
            bundle = saved.value + 1;
         read->is_phi_transfer = true;
         read->phi_swap_bundle = bundle;
         *src = saved;
      }
   }
   free(written);

   /* Sources that alias another destination were saved above. Ordinary
    * edge writes are now independent words. Only an actual wide vector
    * result in the virtual-copy path needs a tuple definition. */
   for (unsigned i = 0; i < active; ++i) {
      const struct lco_phi_transfer *move = &moves[i];
      const bool pair = move->words == 2 && move->dst[0].reg_class == LCO_REG_VGPR;
      const unsigned width = pair ? 2 : 1;
      for (unsigned w = 0; w < move->words; w += width) {
         struct lco_instr *write = lco_builder_insert_at(
            builder, at++, pair ? LCO_OPCODE_P_PARALLELCOPY2 : LCO_OPCODE_P_COPY,
            width, &move->dst[w], width, &move->src[w]);
         if (!write)
            return false;
         write->is_phi_transfer = true;
         write->phi_swap_bundle = bundle;
         if (move->partition && !bundle && move->words == 1)
            write->merge_form = LCO_MERGE_EDGE;
      }
   }
   return true;
}

static bool
block_has_phi(const struct lco_block *block)
{
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (lco_opcode_infos[block->instructions[i]->opcode].is_phi)
         return true;
   return false;
}

/* A forward edge carrying only exact coverage can publish its scalar
 * argument before the branch. On the other successor no use of the phi
 * can be reached without first entering its defining block. A backedge
 * may still need the old value on the other path. */
static bool
needs_phi_edge(const struct lco_block *target, const struct lco_cfg *cfg,
               size_t pred, size_t succ, bool physical)
{
   for (size_t i = 0; i < target->instruction_count; ++i) {
      const struct lco_instr *phi = target->instructions[i];
      if (lco_opcode_infos[phi->opcode].is_phi &&
          (physical || !phi->is_coverage_phi || lco_cfg_dominates(cfg, succ, pred)))
         return true;
   }
   return false;
}

static bool
split_phi_edges(struct lco_program *program, const struct lco_cfg *cfg, bool physical)
{
   for (size_t b = cfg->block_count; b-- > 0;) {
      if (cfg->succ[1][b] == UINT32_MAX)
         continue;
      struct lco_block *pred = program->blocks[b];
      struct lco_instr *branch = pred->instructions[pred->instruction_count - 1];
      struct lco_block *taken = program->blocks[branch->srcs[1].value];
      struct lco_block *fallthrough = program->blocks[b + 1];
      const bool split_taken = needs_phi_edge(taken, cfg, b, cfg->succ[0][b], physical);
      const bool split_fallthrough = needs_phi_edge(fallthrough, cfg, b, b + 1, physical);

      const struct lco_phi_edge taken_input = pred->phi_edge[0];
      const struct lco_phi_edge fallthrough_input = pred->phi_edge[1];
      if (split_taken) {
         struct lco_block *edge = lco_program_insert_block_at(program, b + 1);
         if (!edge)
            return false;
         edge->exit_gate = pred->exit_gate;
         edge->exit_coverage = pred->exit_coverage;
         struct lco_builder builder = lco_builder_init(program, edge);
         if (!lco_build_b(&builder, lco_constant(taken->index)))
            return false;
         edge->phi_edge[0] = taken_input;
         pred->phi_edge[0] = fallthrough_input;
         pred->phi_edge[1] = (struct lco_phi_edge){0};
         /* Let the taken edge enter its copy block by fallthrough. */
         branch->opcode = branch->opcode == LCO_OPCODE_CB ? LCO_OPCODE_CZB
                                                         : LCO_OPCODE_CB;
         branch->srcs[1] = lco_constant(fallthrough->index);
      }
      if (split_fallthrough) {
         struct lco_block *edge =
            lco_program_insert_block_at(program, fallthrough->index);
         if (!edge)
            return false;
         edge->exit_gate = pred->exit_gate;
         edge->exit_coverage = pred->exit_coverage;
         edge->phi_edge[0] = fallthrough_input;
         pred->phi_edge[split_taken ? 0 : 1] = (struct lco_phi_edge){0};
         if (split_taken)
            branch->srcs[1] = lco_constant(edge->index);
      }
   }
   return true;
}

enum phi_phase {
   PREPARE_EDGES,
   LOWER_VIRTUAL,
   LOWER_PHYSICAL,
};

/* Give predicate placement a real use at the eventual vector move. Its
 * allocated gate is read here again when the physical transfer is emitted. */
static bool
prepare_data_join(struct lco_program *program, const struct lco_cfg *cfg, unsigned b,
                  struct lco_instr **phis, unsigned count, unsigned edges)
{
   bool vector = false;
   for (unsigned p = 0; p < count; ++p) {
      struct lco_instr *phi = phis[p];
      vector |= phi->defs[0].reg_class == LCO_REG_VGPR;
      for (unsigned s = 0; s < phi->num_srcs; ++s)
         vector |= phi->srcs[s].kind != LCO_INDEX_CONSTANT && phi->srcs[s].reg_class == LCO_REG_VGPR;
      if (phi->is_gate_phi || phi->is_coverage_phi) {
         if (edges > LCO_MAX_SRCS) {
            program->failure = LCO_FAILURE_INVALID_IR;
            return false;
         }
         for (unsigned e = 0; e < edges; ++e) {
            struct lco_block *pred = program->blocks[cfg->preds[cfg->pred_start[b] + e]];
            struct lco_index src = lco_phi_input(phi, pred, e);
            if (src.kind == LCO_INDEX_TEMP && src.reg_class == LCO_REG_LANE_MASK) {
               /* Residency may park this predicate. Read the bitmap at the
                * incoming edge, where its fill and its defining mask exist. */
               size_t at = pred->instruction_count;
               if (at && lco_opcode_infos[pred->instructions[at - 1]->opcode].is_terminator)
                  --at;
               struct lco_builder builder = lco_builder_init(program, pred);
               struct lco_index word = lco_temp(program, LCO_REG_SGPR);
               if (!lco_builder_insert_at(&builder, at, LCO_OPCODE_S_MOV_B32, 1, &word, 1, &src)) {
                  program->failure = builder.error == LCO_BUILDER_OUT_OF_MEMORY ?
                                     LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
                  return false;
               }
               src = word;
            }
            phi->srcs[e] = src;
         }
         phi->is_gate_phi = phi->is_coverage_phi = false;
         phi->num_srcs = edges;
      }
   }
   if (!vector)
      return true;
   for (unsigned e = 0; e < edges; ++e) {
      struct lco_block *pred = program->blocks[cfg->preds[cfg->pred_start[b] + e]];
      size_t at = pred->instruction_count;
      if (at && lco_opcode_infos[pred->instructions[at - 1]->opcode].is_terminator)
         --at;
      struct lco_builder builder = lco_builder_init(program, pred);
      struct lco_instr *use = lco_builder_insert_at(&builder, at, LCO_OPCODE_P_PHI_GATE, 0, NULL, 0, NULL);
      if (!use) {
         program->failure = builder.error == LCO_BUILDER_OUT_OF_MEMORY ? LCO_FAILURE_OUT_OF_MEMORY :
                                                                          LCO_FAILURE_INVALID_IR;
         return false;
      }
      use->gate = pred->exit_gate;
      /* From here on the marker owns this use, including any spill rewrite. */
      pred->exit_gate = (struct lco_index){0};
   }
   return true;
}

static bool
lower_phis(struct lco_program *program, enum phi_phase phase)
{
   if (!program || !program->block_count)
      return true;
   bool physical = phase == LOWER_PHYSICAL;
   bool any_phi = false;
   for (size_t b = 0; b < program->block_count && !any_phi; ++b)
      any_phi = block_has_phi(program->blocks[b]);
   if (!any_phi)
      return true;

   lco_program_invalidate_live_ranges(program);

   /* Selector-built edge copies can be complete identity groups when a loop
    * carries a value unchanged.  They have no semantics, but keeping their
    * defs makes RA see a second definition of the same phi temp on that edge.
    * Drop only whole groups here; partial groups retain their tuple contract. */
   for (size_t b = 0; !physical && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count;) {
         struct lco_instr *instr = block->instructions[i];
         if (!lco_opcode_infos[instr->opcode].is_parallel_copy ||
             !instr->num_defs || instr->num_defs != instr->num_srcs) {
            ++i;
            continue;
         }
         bool identity = true;
         for (unsigned n = 0; n < instr->num_defs; ++n) {
            const struct lco_index def = instr->defs[n];
            const struct lco_index src = instr->srcs[n];
            if (def.kind != src.kind || def.reg_class != src.reg_class ||
                def.value != src.value) {
               identity = false;
               break;
            }
         }
         if (identity) {
            lco_block_remove_instr_at(block, i);
            free(instr);
         } else
            ++i;
      }
   }
   struct lco_cfg cfg = {0};
   if (!lco_cfg_build(program, &cfg)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (!cfg.resolvable) {
      lco_cfg_finish(&cfg);
      return false;
   }
   for (size_t b = 0; b < cfg.block_count; ++b)
      if (block_has_phi(program->blocks[b]) && !lco_cfg_bind_phi_join(program, &cfg, b)) {
         lco_cfg_finish(&cfg);
         return false;
      }
   if (!lco_cfg_compute_idom(&cfg) || !split_phi_edges(program, &cfg, physical)) {
      lco_cfg_finish(&cfg);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (cfg.block_count != program->block_count) {
      lco_cfg_finish(&cfg);
      if (!lco_cfg_build(program, &cfg)) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      if (!cfg.resolvable) {
         program->failure = LCO_FAILURE_INVALID_IR;
         lco_cfg_finish(&cfg);
         return false;
      }
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      struct lco_instr **phis = NULL;
      unsigned phi_count = 0;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (lco_opcode_infos[block->instructions[i]->opcode].is_phi)
            ++phi_count;
      if (!phi_count)
         continue;
      phis = calloc(phi_count, sizeof(*phis));
      if (!phis) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         lco_cfg_finish(&cfg);
         return false;
      }
      unsigned n = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (lco_opcode_infos[instr->opcode].is_phi)
            phis[n++] = instr;
      }
      const unsigned edges =
         (unsigned)(cfg.pred_start[b + 1] - cfg.pred_start[b]);
      /* A block reached on no edge is an error the selector never produces; a
       * phi there has no source to read. */
      if (!edges) {
         free(phis);
         lco_cfg_finish(&cfg);
         return false;
      }
      for (unsigned p = 0; p < phi_count; ++p) {
         if (!lco_phi_has_inputs(phis[p], edges)) {
            free(phis);
            lco_cfg_finish(&cfg);
            return false;
         }
      }

      bool data_phi = false;
      for (unsigned p = 0; p < phi_count; ++p)
         data_phi |= !phis[p]->is_gate_phi && !phis[p]->is_coverage_phi;
      if (phase == PREPARE_EDGES && data_phi) {
         bool ok = prepare_data_join(program, &cfg, b, phis, phi_count, edges);
         free(phis);
         if (!ok) {
            lco_cfg_finish(&cfg);
            return false;
         }
         continue;
      }

      struct lco_phi_transfer *moves = calloc(phi_count, sizeof(*moves));
      if (!moves) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         free(phis);
         lco_cfg_finish(&cfg);
         return false;
      }
      for (unsigned e = 0; e < edges; ++e) {
         struct lco_block *pred = program->blocks[cfg.preds[cfg.pred_start[b] + e]];
         size_t at = pred->instruction_count;
         struct lco_index gate = pred->exit_gate;
         if (physical) {
            at = lco_phi_transfer_position(pred);
            if (at < pred->instruction_count && pred->instructions[at]->opcode == LCO_OPCODE_P_PHI_GATE) {
               struct lco_instr *marker = pred->instructions[at];
               gate = marker->gate;
               lco_block_remove_instr_at(pred, at);
               free(marker);
            }
         } else {
            while (at && lco_opcode_infos[pred->instructions[at - 1]->opcode].is_terminator)
               --at;
         }
         for (unsigned p = 0; p < phi_count; ++p)
            moves[p] = (struct lco_phi_transfer){
               .words = 1, .dst = {phis[p]->defs[0]},
               .src = {lco_phi_input(phis[p], pred, e)},
            };
         struct lco_builder builder = lco_builder_init(program, pred);
         size_t before = pred->instruction_count;
         bool ok = physical
            ? lco_emit_physical_transfers(&builder, at, moves, phi_count, gate, true)
            : lco_emit_phi_transfers(&builder, at, moves, phi_count);
         if (!ok) {
            if (!physical)
               program->failure = builder.error == LCO_BUILDER_OUT_OF_MEMORY
                                     ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
            free(moves);
            free(phis);
            lco_cfg_finish(&cfg);
            return false;
         }
         for (size_t i = at; i < at + pred->instruction_count - before; ++i)
            if (lco_instr_accepts_gate(pred->instructions[i]))
               pred->instructions[i]->gate = gate;
      }
      free(moves);

      /* The phis have become copies: remove them from the block.  Walk backwards
       * so the indices stay valid. */
      for (size_t i = block->instruction_count; i > 0; --i)
         if (lco_opcode_infos[block->instructions[i - 1]->opcode].is_phi) {
            struct lco_instr *phi = block->instructions[i - 1];
            lco_block_remove_instr_at(block, i - 1);
            free(phi);
         }
      block->phi_join = 0;
      block->phi_arguments = 0;
      free(phis);
   }

   lco_cfg_finish(&cfg);
   return true;
}


bool
lco_lower_phis_program(struct lco_program *program)
{
   return lower_phis(program, LOWER_VIRTUAL);
}

bool
lco_lower_physical_phis(struct lco_program *program)
{
   return lower_phis(program, LOWER_PHYSICAL);
}


bool
lco_prepare_phi_edges(struct lco_program *program)
{
   return lower_phis(program, PREPARE_EDGES);
}
