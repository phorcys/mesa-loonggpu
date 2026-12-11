/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Dominator-scoped value numbering for pure expressions. Only immutable
 * operands can be shared across control flow. A physical predicate or SCC read restricts reuse to the same reaching
 * resource definition, including block parameters. Rewrites are deferred until the dominator walk is complete. */

#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_resource_ssa.h"
#include "lco_passes.h"

#include <stdlib.h>

#include "lco_alloc_override.h"

/* A scoped hash entry: one expression, its representative, and the bucket
 * links that let the scope exit unlink it in O(1). */
struct lco_vn_entry {
   uint64_t key;
   uint32_t temp;
   uint32_t count;
   /* Where the representative is defined, so a fold can be refused when it
    * would keep a value live for a long time: folding extends the
    * representative's live range across every use it replaces, and a pass
    * with no cost model can trade one instruction for a spill.  The ordinal
    * measures distance in the walk order; (block, instr) is the position the
    * live ranges are keyed by. */
   uint32_t ordinal;
   uint32_t block;
   uint32_t instr;
   uint32_t next;
   size_t gate_version;
   size_t scc_version;
};

struct vn_definition {
   struct lco_index intersection_domain;
   unsigned scoped_reads;
   unsigned reads;
   uint32_t count;
   uint32_t block;
   size_t instr;
   bool undominated_use;
};

struct lco_vn_state {
   struct lco_vn_entry *entries;
   size_t entry_count;
   size_t entry_capacity;
   uint32_t *buckets;
   size_t bucket_count;

   struct vn_definition *defs;
   bool fixed_written[LCO_REG_CLASS_COUNT * LCO_FIXED_REGISTER_SLOTS];
   unsigned predicates_written;
   struct lco_resource_ssa resources;

   /* Folded (from, to) pairs, applied after the walk. */
   struct lco_index *replacement;
   size_t fold_count;
   bool changed_operands;

   /* Borrowed, may be NULL: the live ranges the pipeline already built.
    * With them a fold is free when the representative is still live past
    * the use it would replace. */
   const struct lco_live_ranges *ranges;
   /* Refuse a fold in a block whose vector demand is already near the file:
    * the fold itself would not add a register, but the pass runs before
    * allocation and a block at the ceiling has no slack for the copy the new
    * use can force. */
   struct lco_live_pressure pressure;
   unsigned max_demand;
   unsigned min_occurrences;
   unsigned max_distance;
   uint32_t next_ordinal;
   /* LCO_VN_STATS: the three things the per-instruction loop does that can
    * grow with block size, namely hash bucket steps, liveness queries and key
    * computations. */
   size_t stat_lookups;
   size_t stat_chain_steps;
   size_t stat_live_probes;
};

static uint64_t
mix(uint64_t hash, uint64_t value)
{
   return (hash ^ value) * UINT64_C(1099511628211);
}

static uint64_t
operand_hash(struct lco_index src)
{
   uint64_t hash = mix(src.kind, src.reg_class);
   return mix(mix(hash, src.value), src.modifiers);
}

static uint64_t
vn_key(const struct lco_instr *instr, size_t gate_version, size_t scc_version)
{
   uint64_t hash = mix(instr->opcode, instr->defs[0].reg_class);
   hash = mix(hash, instr->unnormalized_coords);
   hash = mix(hash, instr->dmask);
   hash = mix(hash, instr->result_scale | (instr->clamp_result << 2));
   hash = mix(hash, gate_version);
   hash = mix(hash, scc_version);
   hash = mix(hash, operand_hash(instr->gate));
   if (lco_opcode_infos[instr->opcode].is_commutative && instr->num_srcs == 2) {
      uint64_t a = operand_hash(instr->srcs[0]);
      uint64_t b = operand_hash(instr->srcs[1]);
      return mix(mix(hash, MIN2(a, b)), MAX2(a, b));
   }
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      hash = mix(hash, operand_hash(instr->srcs[s]));
   return hash;
}

static bool
same_operand(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.reg_class == b.reg_class &&
          a.value == b.value && a.modifiers == b.modifiers;
}

static bool
same_expression(const struct lco_instr *a, const struct lco_instr *b)
{
   if (a->opcode != b->opcode || a->defs[0].reg_class != b->defs[0].reg_class ||
       a->num_srcs != b->num_srcs || a->dmask != b->dmask ||
       a->result_scale != b->result_scale || a->clamp_result != b->clamp_result ||
       a->unnormalized_coords != b->unnormalized_coords ||
       !same_operand(a->gate, b->gate))
      return false;
   if (a->num_srcs == 2 && lco_opcode_infos[a->opcode].is_commutative &&
       same_operand(a->srcs[0], b->srcs[1]) && same_operand(a->srcs[1], b->srcs[0]))
      return true;
   for (unsigned s = 0; s < a->num_srcs; ++s)
      if (!same_operand(a->srcs[s], b->srcs[s]))
         return false;
   return true;
}

static bool
vn_entry_reserve(struct lco_vn_state *state)
{
   if (state->entry_count < state->entry_capacity)
      return true;
   size_t capacity = state->entry_capacity ? state->entry_capacity * 2 : 256;
   struct lco_vn_entry *grown = realloc(state->entries, capacity * sizeof(*grown));
   if (!grown)
      return false;
   state->entries = grown;
   state->entry_capacity = capacity;
   return true;
}

static bool
stable_operand(const struct lco_vn_state *state, struct lco_index src)
{
   if (src.kind == LCO_INDEX_TEMP)
      return state->defs[src.value].count == 1 && !state->defs[src.value].undominated_use;
   if (src.kind == LCO_INDEX_FIXED) {
      const int slot = lco_index_value_slot(src, 0);
      return slot >= 0 && !state->fixed_written[slot] && src.reg_class != LCO_REG_SCC &&
             !(state->predicates_written & lco_fixed_predicate_bit(src));
   }
   return src.kind == LCO_INDEX_CONSTANT;
}

static bool
vn_candidate(const struct lco_instr *instr, const struct lco_vn_state *state)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   /* A quad permutation is selected by its source, swizzle and gate.
    * Coarse X and Y derivatives both use a broadcast of lane zero. */
   if (!info->can_eliminate ||
       (info->is_pseudo && instr->opcode != LCO_OPCODE_P_QUAD_PERM &&
        instr->opcode != LCO_OPCODE_P_QUAD_SUB) ||
       lco_instr_has_external_effect(instr) ||
       lco_instr_write_count(instr) != 1 || instr->num_srcs == 0 || instr->check_domain ||
       instr->opcode == LCO_OPCODE_V_FIRSTV2S_B32)
      return false;
   const struct lco_index def = instr->defs[0];
   if (def.kind != LCO_INDEX_TEMP || !stable_operand(state, def) ||
       (def.reg_class != LCO_REG_VGPR && def.reg_class != LCO_REG_SGPR &&
        def.reg_class != LCO_REG_LANE_MASK))
      return false;
   if (instr->gate.kind != LCO_INDEX_UNDEF && !stable_operand(state, instr->gate))
      return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (!(instr->srcs[s].kind == LCO_INDEX_FIXED && instr->srcs[s].reg_class == LCO_REG_SCC) &&
          !stable_operand(state, instr->srcs[s]))
         return false;
   return true;
}

static bool
is_mask_compare(enum lco_opcode opcode)
{
   enum lco_format format = lco_opcode_infos[opcode].format;
   return format == LCO_FORMAT_VOP2_COMPARE || format == LCO_FORMAT_VOP_IMM_COMPARE ||
          format == LCO_FORMAT_VOP2_WIDE_COMPARE;
}

/* Prove sub ⊆ domain at a point in a block. A compare clears lanes outside
 * its gate. OR and XOR preserve a common bound; an intersection only needs
 * one bounded input. Follow scalar snapshots back to their reaching write.
 * Stop at a change to the domain, including an implicit RD8 update. */
static bool
mask_contained(const struct lco_program *program, const struct lco_cfg *cfg,
               uint32_t block, size_t before, struct lco_index sub,
               struct lco_index domain, unsigned *budget)
{
   if ((sub.kind != LCO_INDEX_TEMP && !lco_fixed_predicate_bit(sub)) ||
       (domain.kind != LCO_INDEX_TEMP && !lco_fixed_predicate_bit(domain)) ||
       sub.modifiers || domain.modifiers)
      return false;
   if (same_operand(sub, domain))
      return true;

   while (*budget) {
      if (!before) {
         /* A unique incoming edge carries the reaching words unchanged.
          * Stop at joins and at launch. Charge empty blocks to the budget. */
         if (!block || !cfg->resolvable || cfg->pred_start[block + 1] - cfg->pred_start[block] != 1)
            return false;
         --*budget;
         block = cfg->preds[cfg->pred_start[block]];
         before = program->blocks[block]->instruction_count;
         continue;
      }
      --*budget;
      const struct lco_instr *producer = program->blocks[block]->instructions[--before];
      unsigned predicates = lco_instr_predicate_writes(producer);
      bool writes_sub = predicates & lco_fixed_predicate_bit(sub);
      bool writes_domain = predicates & lco_fixed_predicate_bit(domain);
      for (unsigned d = 0; d < lco_instr_write_count(producer); ++d) {
         struct lco_index dst = lco_instr_write_operand(producer, d);
         writes_domain |= same_operand(dst, domain);
         writes_sub |= same_operand(dst, sub);
      }
      if (writes_domain) {
         /* A snapshot and its source denote the same set at the copy.
          * Resolve it only if the other word survived this instruction. */
         bool copy = producer->opcode == LCO_OPCODE_S_MOV_B32 ||
                     (producer->opcode == LCO_OPCODE_S_AND_B32 &&
                      same_operand(producer->srcs[0], producer->srcs[1]));
         return !writes_sub && copy && producer->num_defs == 1 &&
                same_operand(producer->defs[0], domain) &&
                mask_contained(program, cfg, block, before, sub, producer->srcs[0], budget);
      }
      if (!writes_sub)
         continue;
      if (producer->num_defs != 1 || !same_operand(producer->defs[0], sub))
         return false;
      if (is_mask_compare(producer->opcode))
         return mask_contained(program, cfg, block, before, producer->gate, domain, budget);
      switch (producer->opcode) {
      case LCO_OPCODE_S_MOV_B32:
      case LCO_OPCODE_S_ANDN2_B32:
         return mask_contained(program, cfg, block, before, producer->srcs[0], domain, budget);
      case LCO_OPCODE_S_OR_B32:
      case LCO_OPCODE_S_XOR_B32:
         return mask_contained(program, cfg, block, before, producer->srcs[0], domain, budget) &&
                mask_contained(program, cfg, block, before, producer->srcs[1], domain, budget);
      case LCO_OPCODE_S_AND_B32:
         return mask_contained(program, cfg, block, before, producer->srcs[0], domain, budget) ||
                mask_contained(program, cfg, block, before, producer->srcs[1], domain, budget);
      default:
         return false;
      }
   }
   return false;
}

/* Prove relations between immutable bitmaps across block boundaries. Each
 * unfolding uses its defining SSA value; mutable inputs stop the proof. */
static bool
ssa_mask_subset(const struct lco_program *program, const struct lco_vn_state *state,
                struct lco_index sub, struct lco_index domain, unsigned *budget)
{
   if (!*budget || sub.modifiers || domain.modifiers ||
       !stable_operand(state, sub) || !stable_operand(state, domain))
      return false;
   --*budget;
   if (sub.kind == LCO_INDEX_TEMP && state->replacement[sub.value].kind == LCO_INDEX_TEMP)
      sub = state->replacement[sub.value];
   if (domain.kind == LCO_INDEX_TEMP && state->replacement[domain.value].kind == LCO_INDEX_TEMP)
      domain = state->replacement[domain.value];
   if (same_operand(sub, domain))
      return true;
   if (domain.kind == LCO_INDEX_TEMP) {
      const struct vn_definition *def = &state->defs[domain.value];
      const struct lco_instr *ins = program->blocks[def->block]->instructions[def->instr];
      /* Q is contained in WQM(Q), including when Q is empty. */
      if ((ins->opcode == LCO_OPCODE_S_MOV_B32 || ins->opcode == LCO_OPCODE_S_WQM_B32) &&
          ssa_mask_subset(program, state, sub, ins->srcs[0], budget))
         return true;
   }
   if (sub.kind != LCO_INDEX_TEMP)
      return false;
   const struct vn_definition *def = &state->defs[sub.value];
   const struct lco_instr *ins = program->blocks[def->block]->instructions[def->instr];
   if (is_mask_compare(ins->opcode))
      return ssa_mask_subset(program, state, ins->gate, domain, budget);
   if (ins->opcode == LCO_OPCODE_S_MOV_B32 || ins->opcode == LCO_OPCODE_S_ANDN2_B32)
      return ssa_mask_subset(program, state, ins->srcs[0], domain, budget);
   return ins->opcode == LCO_OPCODE_S_AND_B32 &&
          (ssa_mask_subset(program, state, ins->srcs[0], domain, budget) ||
           ssa_mask_subset(program, state, ins->srcs[1], domain, budget));
}

/* Both arms of a partition observe membership only inside their common
 * domain. AND and ANDN2 keep their results when the comparison runs there. The AND still defines SCC if SCC is live.
 * Do this before hashing the comparison so VN observes its actual gate. */
static void
narrow_compare_gate(struct lco_vn_state *state, const struct lco_program *program,
                    const struct lco_cfg *cfg, uint32_t block, size_t position,
                    struct lco_instr *cmp)
{
   struct lco_index value = cmp->defs[0];
   if (!is_mask_compare(cmp->opcode) || value.kind != LCO_INDEX_TEMP ||
       !stable_operand(state, value))
      return;
   const struct vn_definition *def = &state->defs[value.value];
   struct lco_index domain = def->intersection_domain;
   if (!def->scoped_reads || def->reads != def->scoped_reads || domain.kind != LCO_INDEX_TEMP ||
       domain.modifiers || !stable_operand(state, domain))
      return;
   const struct vn_definition *bound = &state->defs[domain.value];
   const struct lco_instr *builder = program->blocks[bound->block]->instructions[bound->instr];
   /* Selection may construct the parent after the condition. If its
    * intersection just repeats a known subset, use the earlier name. */
   if (builder->opcode == LCO_OPCODE_S_AND_B32) {
      for (unsigned i = 0; i < 2; ++i) {
         struct lco_index part = builder->srcs[i];
         unsigned budget = 32;
         if (part.kind == LCO_INDEX_TEMP &&
             ssa_mask_subset(program, state, part, builder->srcs[1 - i], &budget)) {
            domain = part;
            bound = &state->defs[domain.value];
            break;
         }
      }
   }
   if ((domain.reg_class != LCO_REG_LANE_MASK && domain.reg_class != LCO_REG_SGPR) ||
       same_operand(cmp->gate, domain))
      return;
   if (bound->block == block ? bound->instr >= position : !lco_cfg_dominates(cfg, bound->block, block))
      return;
   unsigned budget = 32;
   if (ssa_mask_subset(program, state, domain, cmp->gate, &budget)) {
      cmp->gate = domain;
      state->changed_operands = true;
   }
}

/* Representatives are installed in dominator order. A replacement may
 * already have a representative when several nested regions are folded. */
static void
vn_replace(struct lco_vn_state *state, struct lco_index dst, struct lco_index src)
{
   struct lco_index prior = state->replacement[src.value];
   state->replacement[dst.value] = prior.kind == LCO_INDEX_TEMP ? prior : src;
   ++state->fold_count;
}

/* Whether the definition in @entry is still needed after position
 * (@block, @instr): if it is, folding a use here adds no live range at all,
 * which is the cheap case the distance budget exists to approximate. */
static bool
vn_still_live_after(const struct lco_live_ranges *ranges, uint32_t temp,
                    uint32_t block, uint32_t instr, uint32_t def_block,
                    uint32_t def_instr)
{
   if (!ranges || !ranges->resolvable || temp >= ranges->temp_count)
      return false;
   for (uint32_t r = 0; r < ranges->count[temp]; ++r) {
      const struct lco_live_range *range =
         &ranges->ranges[ranges->start[temp] + r];
      if (range->def_block != def_block || range->def_instr != def_instr)
         continue;
      if (range->end_block > block)
         return true;
      return range->end_block == block && range->end_instr > instr;
   }
   return false;
}

static bool
vn_visit_block(struct lco_vn_state *state, const struct lco_program *program,
               const struct lco_cfg *cfg, uint32_t block)
{
   const size_t mark = state->entry_count;
   const struct lco_resource_block *resources = &state->resources.blocks[block];
   size_t versions[LCO_RESOURCE_COUNT];
   unsigned undefined = resources->undefined_in;
   memcpy(versions, resources->in, sizeof(versions));
   const struct lco_block *blk = program->blocks[block];

   const bool tight = state->ranges &&
      lco_live_ranges_block_demand(state->ranges, block) >= state->max_demand;
   if (tight && !state->pressure.before && !lco_live_pressure_build(program, &state->pressure))
      return false;
   const uint32_t *before = tight ? lco_live_pressure_before(&state->pressure, block, 0) : NULL;
   const uint32_t peak = before ? state->pressure.block_peak[block * LCO_REG_CLASS_COUNT + LCO_REG_VGPR] : 0;
   size_t last_peak = 0;
   for (size_t i = 0; i < blk->instruction_count; ++i) {
      struct lco_instr *instr = blk->instructions[i];
      if (before && before[i * LCO_REG_CLASS_COUNT + LCO_REG_VGPR] == peak)
         last_peak = i;
      narrow_compare_gate(state, program, cfg, block, i, instr);
      const uint32_t ordinal = state->next_ordinal++;

      const int gate = lco_instr_physical_gate(instr);
      const size_t version = gate >= 0 ? versions[gate] : 0;
      const size_t scc_version = lco_instr_reads_scc(instr) ? versions[LCO_RESOURCE_SCC] : 0;

      /* Redirect only the bitmap result. DCE retains the original AND if its
       * architectural SCC result has a consumer. */
      if (instr->opcode == LCO_OPCODE_S_AND_B32 && instr->num_defs == 1 &&
          instr->defs[0].kind == LCO_INDEX_TEMP && instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
          stable_operand(state, instr->defs[0])) {
         for (unsigned side = 0; side < 2; ++side) {
            struct lco_index bits = instr->srcs[side];
            unsigned local_budget = 64, ssa_budget = 32;
            if (bits.kind == LCO_INDEX_TEMP && bits.reg_class == LCO_REG_LANE_MASK &&
                stable_operand(state, bits) &&
                (mask_contained(program, cfg, block, i, bits, instr->srcs[1 - side], &local_budget) ||
                 ssa_mask_subset(program, state, bits, instr->srcs[1 - side], &ssa_budget))) {
               vn_replace(state, instr->defs[0], bits);
               break;
            }
         }
      }

      if (!(gate >= 0 && (undefined & (1u << gate))) &&
          !(scc_version && (undefined & (1u << LCO_RESOURCE_SCC))) &&
          vn_candidate(instr, state) &&
          !(i && blk->instructions[i - 1]->opcode == LCO_OPCODE_PREFIX_TP4)) {
         const uint64_t key = vn_key(instr, version, scc_version);
         const size_t bucket = (size_t)(key & (state->bucket_count - 1));
         uint32_t entry_index = state->buckets[bucket];
         bool matched = false;
         ++state->stat_lookups;
         while (entry_index != UINT32_MAX) {
            struct lco_vn_entry *entry = &state->entries[entry_index];
            ++state->stat_chain_steps;
            if (entry->key == key && entry->scc_version == scc_version &&
                entry->gate_version == version &&
                ((instr->opcode != LCO_OPCODE_P_QUAD_PERM &&
                  instr->opcode != LCO_OPCODE_P_QUAD_SUB) || entry->block == block) &&
                same_expression(program->blocks[entry->block]->instructions[entry->instr], instr)) {
               ++entry->count;
               const bool near =
                  ordinal - entry->ordinal <= state->max_distance;
               /* A fold that adds no live range is free, however far away the
                * representative is: it is already live here. */
               ++state->stat_live_probes;
               const bool free_fold = vn_still_live_after(
                  state->ranges, entry->temp, block, (uint32_t)i,
                  entry->block, entry->instr);
               /* A local common expression can be dead between its two
                * evaluations. Extending that range across the vector pressure
                * peak costs a register even though both uses share a block. */
               const bool local = entry->block == block && state->ranges;
               const bool crosses_peak = tight && local &&
                  instr->defs[0].reg_class == LCO_REG_VGPR && entry->instr < last_peak &&
                  !vn_still_live_after(state->ranges, entry->temp, block, last_peak - 1,
                                       entry->block, entry->instr);
               const bool worth_folding = free_fold || (near && (!tight || (local && !crosses_peak)));
               if (entry->count >= state->min_occurrences && worth_folding) {
                  vn_replace(state, instr->defs[0],
                             program->blocks[entry->block]->instructions[entry->instr]->defs[0]);
                  matched = true;
               }
               break;
            }
            entry_index = entry->next;
         }
         if (!matched) {
            if (!vn_entry_reserve(state))
               return false;
            const size_t index = state->entry_count++;
            state->entries[index] = (struct lco_vn_entry){
               .key = key,
               .temp = instr->defs[0].value,
               .count = 1,
               .next = state->buckets[bucket],
               .gate_version = version,
               .scc_version = scc_version,
               .ordinal = ordinal,
               .block = block,
               .instr = (uint32_t)i,
            };
            state->buckets[bucket] = (uint32_t)index;
         }
      }

      lco_resource_ssa_write(instr, resources->first_instruction + i, versions);
      undefined &= ~lco_instr_predicate_writes(instr);
      if (lco_instr_defines_scc(instr))
         undefined &= ~(1u << LCO_RESOURCE_SCC);
   }

   for (uint32_t c = cfg->child_start[block]; c < cfg->child_start[block + 1]; ++c)
      if (!vn_visit_block(state, program, cfg, cfg->children[c]))
         return false;

   while (state->entry_count > mark) {
      const struct lco_vn_entry *entry = &state->entries[--state->entry_count];
      state->buckets[entry->key & (state->bucket_count - 1)] = entry->next;
   }
   return true;
}

/* A mutable scalar home may currently hold an immutable predicate. Trace its
 * latest write over single-predecessor edges. A join can supply a different
 * bitmap, even if an earlier copy of this predicate dominates the join. */
static struct lco_index
reaching_predicate(const struct lco_vn_state *state, const struct lco_program *program,
                   const struct lco_cfg *cfg, uint32_t block, size_t before,
                   struct lco_index home)
{
   for (unsigned budget = 64; budget; --budget) {
      if (!before) {
         if (!block || cfg->pred_start[block + 1] - cfg->pred_start[block] != 1)
            break;
         block = cfg->preds[cfg->pred_start[block]];
         before = program->blocks[block]->instruction_count;
         continue;
      }
      const struct lco_instr *writer = program->blocks[block]->instructions[--before];
      for (unsigned d = 0; d < lco_instr_write_count(writer); ++d) {
         if (!same_operand(lco_instr_write_operand(writer, d), home))
            continue;
         if (writer->opcode != LCO_OPCODE_P_COPY || writer->num_srcs != 1 ||
             writer->gate.kind != LCO_INDEX_UNDEF)
            return home;
         struct lco_index src = writer->srcs[0];
         if (src.kind != LCO_INDEX_TEMP || src.value >= program->next_temp ||
             src.reg_class != LCO_REG_LANE_MASK || src.modifiers)
            return home;
         const struct vn_definition *def = &state->defs[src.value];
         if (def->count == 1 && (def->block == block ? def->instr < before :
                                 lco_cfg_dominates(cfg, def->block, block)))
            return src;
         return home;
      }
   }
   return home;
}

/* Resolve bitmap operands before counting their users. Compare narrowing
 * and VN must both see a use introduced by forwarding a scalar copy. */
static bool
forward_predicate_sources(const struct lco_vn_state *state, const struct lco_program *program,
                          const struct lco_cfg *cfg, uint32_t block, size_t position,
                          struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   bool bitmap_alu = instr->num_defs && instr->defs[0].reg_class == LCO_REG_LANE_MASK &&
                     (info->format == LCO_FORMAT_SOP1 || info->format == LCO_FORMAT_SOP2);
   if (!bitmap_alu && instr->opcode != LCO_OPCODE_CB && instr->opcode != LCO_OPCODE_CZB)
      return false;

   bool changed = false;
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      struct lco_index home = instr->srcs[s];
      if (home.kind == LCO_INDEX_TEMP && home.reg_class == LCO_REG_SGPR && !home.modifiers &&
          (info->src_types[s] & LCO_OPERAND_LANE_MASK)) {
         instr->srcs[s] = reaching_predicate(state, program, cfg, block, position, home);
         changed |= !same_operand(instr->srcs[s], home);
      }
   }
   return changed;
}

static bool
vn_collect_definitions(struct lco_vn_state *state, const struct lco_program *program,
                       const struct lco_cfg *cfg)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         state->predicates_written |= lco_instr_predicate_writes(instr);
         for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
            const struct lco_index dst = lco_instr_write_operand(instr, d);
            if (dst.kind == LCO_INDEX_TEMP) {
               if (dst.value >= program->next_temp)
                  return false;
               struct vn_definition *def = &state->defs[dst.value];
               ++def->count;
               def->block = b;
               def->instr = i;
            } else if (dst.kind == LCO_INDEX_FIXED) {
               const int slot = lco_index_value_slot(dst, 0);
               if (slot >= 0)
                  state->fixed_written[slot] = true;
            }
         }
      }
   }
   const struct lco_index abi[] = {program->entry_exec, program->saved_exec,
                                   program->selection_exec, program->gs_body_exec};
   for (unsigned i = 0; i < ARRAY_SIZE(abi); ++i)
      if (abi[i].kind == LCO_INDEX_TEMP && abi[i].value < program->next_temp)
         ++state->defs[abi[i].value].reads;
   /* Single assignment alone does not prove SSA dominance. A loop can
    * use a previous iteration's definition before this iteration sets it. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (block->exit_gate.kind == LCO_INDEX_TEMP && block->exit_gate.value < program->next_temp)
         ++state->defs[block->exit_gate.value].reads;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         state->changed_operands |= forward_predicate_sources(state, program, cfg, b, i, instr);
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
            if (src.kind == LCO_INDEX_TEMP) {
               if (src.value >= program->next_temp)
                  return false;
               struct vn_definition *def = &state->defs[src.value];
               ++def->reads;
               if (!src.modifiers && s < instr->num_srcs &&
                   (instr->opcode == LCO_OPCODE_S_AND_B32 ||
                    (instr->opcode == LCO_OPCODE_S_ANDN2_B32 && s == 1))) {
                  struct lco_index domain = instr->srcs[1 - s];
                  if (!def->scoped_reads)
                     def->intersection_domain = domain;
                  if (same_operand(def->intersection_domain, domain))
                     ++def->scoped_reads;
               }
               if (def->count == 1 && (def->block == b ? def->instr >= i :
                                        !lco_cfg_dominates(cfg, def->block, b)))
                  def->undominated_use = true;
            }
         }
      }
   }
   return true;
}

bool
lco_vn_program_with_liveness(struct lco_program *program,
                            const struct lco_live_ranges *ranges)
{
   if (!program || !program->block_count || !program->next_temp)
      return true;

   struct lco_vn_state state = {0};
   struct lco_cfg cfg = {0};
   const char *min_env = lco_flag_value(LCO_FLAG_VN_MIN);
   bool ok = lco_cfg_build(program, &cfg);
   if (ok && !cfg.resolvable) {
      lco_cfg_finish(&cfg);
      program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   state.ranges = ranges;
   const char *demand_env = lco_flag_value(LCO_FLAG_VN_MAX_DEMAND);
   state.max_demand =
      demand_env ? (unsigned)strtoul(demand_env, NULL, 10) : 200;
   if (!state.max_demand)
      state.max_demand = 200;
   state.min_occurrences = min_env ? (unsigned)strtoul(min_env, NULL, 10) : 2;
   const char *distance_env = lco_flag_value(LCO_FLAG_VN_MAX_DISTANCE);
   state.max_distance =
      distance_env ? (unsigned)strtoul(distance_env, NULL, 10) : 1000;
   if (!state.max_distance)
      state.max_distance = 1000;
   if (!state.min_occurrences)
      state.min_occurrences = 2;

   state.bucket_count = 1;
   while (state.bucket_count < program->block_count * 64 + 64)
      state.bucket_count *= 2;
   state.buckets = malloc(state.bucket_count * sizeof(*state.buckets));
   state.defs = calloc(program->next_temp, sizeof(*state.defs));
   state.replacement = calloc(program->next_temp, sizeof(*state.replacement));
   ok = ok && state.buckets && state.defs && state.replacement && lco_cfg_compute_dom_children(&cfg);
   if (ok) {
      for (size_t i = 0; i < state.bucket_count; ++i)
         state.buckets[i] = UINT32_MAX;
      if (!vn_collect_definitions(&state, program, &cfg)) {
         program->failure = LCO_FAILURE_INVALID_IR;
         ok = false;
      } else if (lco_resource_ssa_build(program, &cfg, &state.resources)) {
         ok = vn_visit_block(&state, program, &cfg, 0);
      } else {
         ok = false;
      }
   }

   if (ok && lco_flag_value(LCO_FLAG_VN_STATS) && state.fold_count)
      fprintf(stderr, "VN: folded %zu expressions\n", state.fold_count);
   if (ok && lco_flag_value(LCO_FLAG_VN_STATS))
      fprintf(stderr,
              "VN: lookups=%zu chain_steps=%zu live_probes=%zu buckets=%zu\n",
              state.stat_lookups, state.stat_chain_steps, state.stat_live_probes,
              state.bucket_count);

   if (ok && state.fold_count)
      lco_program_apply_temp_replacements(program, state.replacement);
   if (state.changed_operands)
      lco_program_invalidate_live_ranges(program);
   if (!ok && program->failure == LCO_FAILURE_NONE)
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;

   lco_live_pressure_finish(&state.pressure);
   lco_resource_ssa_finish(&state.resources);
   free(state.replacement);
   free(state.defs);
   free(state.entries);
   free(state.buckets);
   lco_cfg_finish(&cfg);
   return ok;
}

bool
lco_vn_program(struct lco_program *program)
{
   return lco_vn_program_with_liveness(program, NULL);
}
