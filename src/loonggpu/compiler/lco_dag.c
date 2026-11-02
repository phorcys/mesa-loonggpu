/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_dag.h"

#include "lco_flags.h"
#include "lco_opcodes.h"

#include <stdlib.h>
#include <string.h>

static bool
same_location(struct lco_index a, struct lco_index b)
{
   if (a.kind == LCO_INDEX_CONSTANT || b.kind == LCO_INDEX_CONSTANT)
      return false;
   return a.kind == b.kind && a.value == b.value &&
          a.reg_class == b.reg_class;
}

/* Instructions whose ordering the explicit operands do not express: SCC is
 * consumed implicitly by the conditional branches, and a lane-mask clobber
 * (the generated column) rewrites the execution mask without naming it.  The
 * dependency graph has to carry those edges or a scheduler may move a writer
 * past its consumer. */
struct implicit_flags {
   bool writes_scc;
   bool reads_scc;
   bool writes_lane_mask;
   bool reads_lane_mask;
};

static struct implicit_flags
implicit_dependencies(const struct lco_instr *instr)
{
   struct implicit_flags flags = {0};
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const struct lco_index def = instr->defs[d];
      if (def.kind == LCO_INDEX_CONSTANT)
         continue;
      if (def.reg_class == LCO_REG_SCC)
         flags.writes_scc = true;
      else if (def.reg_class == LCO_REG_LANE_MASK)
         flags.writes_lane_mask = true;
   }
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      const struct lco_index src = instr->srcs[s];
      if (src.kind == LCO_INDEX_CONSTANT)
         continue;
      if (src.reg_class == LCO_REG_SCC)
         flags.reads_scc = true;
      else if (src.reg_class == LCO_REG_LANE_MASK)
         flags.reads_lane_mask = true;
   }
   if (instr->opcode == LCO_OPCODE_CB || instr->opcode == LCO_OPCODE_CZB)
      flags.reads_scc = true;
   if (lco_opcode_infos[instr->opcode].lane_mask_clobber !=
       LCO_LANE_MASK_CLOBBER_NONE)
      flags.writes_lane_mask = true;
   return flags;
}

static bool
hazard(const struct lco_instr *from, const struct lco_instr *to)
{
   for (unsigned d = 0; d < from->num_defs; ++d) {
      for (unsigned s = 0; s < to->num_srcs; ++s)
         if (same_location(from->defs[d], to->srcs[s]))
            return true;
      for (unsigned d2 = 0; d2 < to->num_defs; ++d2)
         if (same_location(from->defs[d], to->defs[d2]))
            return true;
   }
   for (unsigned s = 0; s < from->num_srcs; ++s)
      for (unsigned d = 0; d < to->num_defs; ++d)
         if (same_location(from->srcs[s], to->defs[d]))
            return true;
   return false;
}

bool
lco_dependency_dag_build(const struct lco_program *program, size_t block,
                         struct lco_dependency_dag *dag)
{
   if (!dag)
      return false;
   memset(dag, 0, sizeof(*dag));
   if (!program || block >= program->block_count)
      return false;
   const struct lco_block *ir = program->blocks[block];
   const size_t count = ir->instruction_count;
   uint32_t *start = calloc(count + 1, sizeof(*start));
   uint32_t *counts = calloc(count ? count : 1, sizeof(*counts));
   if (!start || !counts) {
      free(start);
      free(counts);
      return false;
   }
   struct implicit_flags *flags = calloc(count ? count : 1, sizeof(*flags));
   if (!flags) {
      free(start);
      free(counts);
      return false;
   }
   for (size_t i = 0; i < count; ++i)
      flags[i] = implicit_dependencies(ir->instructions[i]);
   for (size_t i = 0; i < count; ++i) {
      const struct lco_instr *a = ir->instructions[i];
      for (size_t j = i + 1; j < count; ++j) {
         const struct lco_instr *b = ir->instructions[j];
         const bool memory = lco_opcode_infos[a->opcode].wait_class != 0 &&
                             lco_opcode_infos[b->opcode].wait_class != 0;
         const bool scc = flags[i].writes_scc &&
                          (flags[j].reads_scc || flags[j].writes_scc);
         const bool lane_mask =
            flags[i].writes_lane_mask &&
            (flags[j].reads_lane_mask || flags[j].writes_lane_mask);
         if (hazard(a, b) || memory || scc || lane_mask)
            ++counts[i];
      }
   }
   for (size_t i = 0; i < count; ++i)
      start[i + 1] = start[i] + counts[i];
   uint32_t *edges = malloc(start[count] ? start[count] * sizeof(*edges) : 1);
   if (!edges) {
      free(flags);
      free(start);
      free(counts);
      return false;
   }
   uint32_t *fill = calloc(count ? count : 1, sizeof(*fill));
   if (!fill) {
      free(edges);
      free(flags);
      free(start);
      free(counts);
      return false;
   }
   for (size_t i = 0; i < count; ++i) {
      const struct lco_instr *a = ir->instructions[i];
      for (size_t j = i + 1; j < count; ++j) {
         const struct lco_instr *b = ir->instructions[j];
         const bool memory = lco_opcode_infos[a->opcode].wait_class != 0 &&
                             lco_opcode_infos[b->opcode].wait_class != 0;
         const bool scc = flags[i].writes_scc &&
                          (flags[j].reads_scc || flags[j].writes_scc);
         const bool lane_mask =
            flags[i].writes_lane_mask &&
            (flags[j].reads_lane_mask || flags[j].writes_lane_mask);
         if (hazard(a, b) || memory || scc || lane_mask)
            edges[start[i] + fill[i]++] = (uint32_t)j;
      }
   }
   free(fill);
   free(flags);
   free(counts);
   dag->instruction_count = count;
   dag->edge_count = start[count];
   dag->edge_start = start;
   dag->edges = edges;
   return true;
}

void
lco_dependency_dag_finish(struct lco_dependency_dag *dag)
{
   if (!dag)
      return;
   free(dag->edge_start);
   free(dag->edges);
   memset(dag, 0, sizeof(*dag));
}

bool
lco_dependency_dag_has_edge(const struct lco_dependency_dag *dag, uint32_t from,
                            uint32_t to)
{
   if (!dag || from >= dag->instruction_count)
      return false;
   for (uint32_t e = dag->edge_start[from]; e < dag->edge_start[from + 1]; ++e)
      if (dag->edges[e] == to)
         return true;
   return false;
}

bool
lco_dependency_dag_compute_heights(const struct lco_dependency_dag *dag,
                                   const uint32_t *latency, uint32_t *height)
{
   if (!dag || !dag->edge_start || !height)
      return false;
   for (size_t i = dag->instruction_count; i-- > 0;) {
      const uint32_t self = latency ? latency[i] : 1;
      uint32_t best = self;
      for (uint32_t e = dag->edge_start[i]; e < dag->edge_start[i + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         const uint32_t candidate = self + height[succ];
         if (candidate > best)
            best = candidate;
      }
      height[i] = best;
   }
   return true;
}

uint32_t
lco_dag_instruction_latency(const struct lco_instr *instr)
{
   if (!instr)
      return 1;
   if (lco_opcode_infos[instr->opcode].wait_class != 0)
      return 8;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
         return 4;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
         return 4;
   /* Opt-in (default off): use the opcode table's latency_class and model an
    * unknown class conservatively instead of as fast. */
   if (lco_flag_value(LCO_FLAG_DAG_LATENCY_CLASS)) {
      const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
      /* Prefer the per-op tick value when the table has one, otherwise the
       * class. */
      if (info->latency_ticks)
         return info->latency_ticks > 64 ? 64 : info->latency_ticks;
      /* The class value is a family median: class 1 (scalar/compare) 2
       * ticks, class 2 (vector ALU) 8, class 3 17.  An unknown family stays
       * conservative at 2. */
      switch (info->latency_class) {
      case 1: return 2;
      case 2: return 8;
      case 3: return 17;
      default: return 2;
      }
   }
   return 1;
}
bool
lco_dependency_dag_apply_order(struct lco_program *program, size_t block,
                              const uint32_t *order)
{
   if (!program || block >= program->block_count || !order)
      return false;
   struct lco_block *ir = program->blocks[block];
   const size_t count = ir->instruction_count;
   if (!count)
      return true;
   struct lco_instr **reordered = malloc(count * sizeof(*reordered));
   bool *seen = calloc(count, sizeof(*seen));
   if (!reordered || !seen) {
      free(reordered);
      free(seen);
      return false;
   }
   size_t out = 0;
   for (size_t i = 0; i < count; ++i) {
      const uint32_t at = order[i];
      if (at >= count || seen[at] || at + 1 == count)
         continue;
      seen[at] = true;
      reordered[out++] = ir->instructions[at];
   }
   seen[count - 1] = true;
   reordered[out++] = ir->instructions[count - 1];
   free(seen);
   if (out != count) {
      free(reordered);
      return false;
   }
   memcpy(ir->instructions, reordered, count * sizeof(*reordered));
   free(reordered);
   return true;
}

bool
lco_dependency_dag_schedule_range(const struct lco_dependency_dag *dag,
                                  const uint32_t *latency, uint32_t first,
                                  uint32_t count, uint32_t *order)
{
   if (!dag || !dag->edge_start || !order || count == 0 ||
       first >= dag->instruction_count ||
       first + count > dag->instruction_count)
      return false;
   uint32_t *height = calloc(count, sizeof(*height));
   uint32_t *indegree = calloc(count, sizeof(*indegree));
   bool *ready = calloc(count, sizeof(*ready));
   if (!height || !indegree || !ready) {
      free(height);
      free(indegree);
      free(ready);
      return false;
   }
   for (uint32_t i = 0; i < count; ++i)
      for (uint32_t e = dag->edge_start[first + i];
           e < dag->edge_start[first + i + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ >= first && succ < first + count)
            ++indegree[succ - first];
      }
   for (uint32_t i = count; i-- > 0;) {
      const uint32_t self = latency ? latency[first + i] : 1;
      uint32_t best = self;
      for (uint32_t e = dag->edge_start[first + i];
           e < dag->edge_start[first + i + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ < first || succ >= first + count)
            continue;
         const uint32_t candidate = self + height[succ - first];
         if (candidate > best)
            best = candidate;
      }
      height[i] = best;
   }
   for (uint32_t i = 0; i < count; ++i)
      ready[i] = indegree[i] == 0;
   uint32_t emitted = 0;
   while (emitted < count) {
      uint32_t best = UINT32_MAX;
      for (uint32_t i = 0; i < count; ++i)
         if (ready[i] && (best == UINT32_MAX || height[i] > height[best]))
            best = i;
      if (best == UINT32_MAX) {
         free(height);
         free(indegree);
         free(ready);
         return false;
      }
      order[emitted++] = first + best;
      ready[best] = false;
      for (uint32_t e = dag->edge_start[first + best];
           e < dag->edge_start[first + best + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ < first || succ >= first + count)
            continue;
         if (--indegree[succ - first] == 0)
            ready[succ - first] = true;
      }
   }
   free(height);
   free(indegree);
   free(ready);
   return true;
}

bool
lco_dependency_dag_apply_order_range(struct lco_program *program, size_t block,
                                     uint32_t first, uint32_t count,
                                     const uint32_t *order)
{
   if (!program || block >= program->block_count || !order || count == 0)
      return false;
   struct lco_block *ir = program->blocks[block];
   if (first >= ir->instruction_count ||
       first + count > ir->instruction_count)
      return false;
   struct lco_instr **reordered = malloc(count * sizeof(*reordered));
   bool *seen = calloc(count, sizeof(*seen));
   if (!reordered || !seen) {
      free(reordered);
      free(seen);
      return false;
   }
   uint32_t out = 0;
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t at = order[i];
      if (at < first || at >= first + count || seen[at - first])
         continue;
      seen[at - first] = true;
      reordered[out++] = ir->instructions[at];
   }
   free(seen);
   if (out != count) {
      free(reordered);
      return false;
   }
   memcpy(&ir->instructions[first], reordered, count * sizeof(*reordered));
   free(reordered);
   return true;
}

bool
lco_dependency_dag_schedule(const struct lco_dependency_dag *dag,
                            const uint32_t *latency, uint32_t *order)
{
   if (!dag || !dag->edge_start || !order)
      return false;
   const size_t count = dag->instruction_count;
   uint32_t *height = malloc((count ? count : 1) * sizeof(*height));
   uint32_t *indegree = calloc(count ? count : 1, sizeof(*indegree));
   bool *ready = calloc(count ? count : 1, sizeof(*ready));
   if (!height || !indegree || !ready) {
      free(height);
      free(indegree);
      free(ready);
      return false;
   }
   for (size_t i = 0; i < count; ++i)
      for (uint32_t e = dag->edge_start[i]; e < dag->edge_start[i + 1]; ++e)
         ++indegree[dag->edges[e]];
   for (size_t i = 0; i < count; ++i)
      ready[i] = indegree[i] == 0;
   lco_dependency_dag_compute_heights(dag, latency, height);
   size_t emitted = 0;
   while (emitted < count) {
      uint32_t best = UINT32_MAX;
      for (size_t i = 0; i < count; ++i)
         if (ready[i] &&
             (best == UINT32_MAX || height[i] > height[best]))
            best = (uint32_t)i;
      if (best == UINT32_MAX) {
         free(height);
         free(indegree);
         free(ready);
         return false;
      }
      order[emitted++] = best;
      ready[best] = false;
      for (uint32_t e = dag->edge_start[best]; e < dag->edge_start[best + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (--indegree[succ] == 0)
            ready[succ] = true;
      }
   }
   free(height);
   free(indegree);
   free(ready);
   return true;
}
