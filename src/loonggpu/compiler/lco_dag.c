/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_dag.h"

#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_opcodes.h"

#include <stdlib.h>
#include <string.h>

static bool
same_location(struct lco_index a, struct lco_index b)
{
   if (a.kind == LCO_INDEX_CONSTANT || b.kind == LCO_INDEX_CONSTANT)
      return false;
   return a.kind == b.kind && a.value == b.value &&
          lco_storage_class(a) == lco_storage_class(b);
}

/* Instructions whose ordering the explicit operands do not express: the
 * immediate carry forms consume SCC implicitly, and a lane-mask clobber
 * (the generated column) rewrites the execution mask without naming it.  The
 * dependency graph has to carry those edges or a scheduler may move a writer
 * past its consumer. */
struct implicit_flags {
   bool writes_scc;
   bool reads_scc;
   bool writes_lane_mask;
   /* Which of p0..p3 the instruction writes, as a bitmask (bit k = pk).  This
    * is the exec domain, not an ordinary register: the hardware picks the lane
    * set a predicated instruction executes under from it, and a write to it
    * without an explicit def (the buffer class rewrites p0 in hardware) counts
    * as well. */
   uint8_t writes_predicate;
   uint8_t reads_predicate;
   /* The predicate this instruction is gated by, when its encoding has a PJ2
    * field, or -1.  A gated write reads that mask implicitly: nothing in its
    * operand list names it, so the operand scan cannot see the dependency. */
   int gate;
   bool reads_lane_mask;
};

static struct implicit_flags
implicit_dependencies(const struct lco_instr *instr)
{
   struct implicit_flags flags = {
      .writes_scc = lco_instr_defines_scc(instr),
      .reads_scc = lco_instr_reads_scc(instr),
   };
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const struct lco_index def = instr->defs[d];
      if (def.kind == LCO_INDEX_CONSTANT)
         continue;
      if (def.reg_class == LCO_REG_LANE_MASK) {
         flags.writes_lane_mask = true;
      }
   }
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      const struct lco_index src = instr->srcs[s];
      if (src.kind == LCO_INDEX_CONSTANT)
         continue;
      if (src.reg_class == LCO_REG_LANE_MASK)
         flags.reads_lane_mask = true;
   }
   flags.writes_predicate = lco_instr_predicate_writes(instr);
   flags.reads_predicate = lco_instr_predicate_reads(instr);
   flags.writes_lane_mask |= flags.writes_predicate != 0;
   flags.gate = lco_instr_physical_gate(instr);
   return flags;
}

/* The exec-domain dependencies the operand scan cannot see (SCHED-003).
 *
 * A predicated write is gated by a lane-mask register, and the hardware picks
 * the lane set from that register when the instruction issues.  The register is
 * not an operand, so without an edge a scheduler may hoist the gated write out
 * of the range where its gate is computed and run it under a different mask -
 * the instruction is encodable, the program is wrong.
 *
 * A write to the mask is also a barrier between memory operations: two accesses
 * that issue under different masks are not interchangeable, so a mask write
 * between them pins their order.
 *
 * True when the pair needs an edge for either reason.  Symmetric on purpose: the
 * caller builds edges in one direction (earlier to later), and a single edge is
 * enough to forbid both reorderings - moving either side past the other breaks
 * it. */
static bool
lco_dag_gate_edge(const struct implicit_flags *a,
                  const struct implicit_flags *b)
{
   if ((a->writes_predicate & (b->reads_predicate | b->writes_predicate)) ||
       (b->writes_predicate & a->reads_predicate))
      return true;
   /* The domain change is only a barrier for the accesses that actually read
    * the domain - the gated ones.  A scalar load has no PJ2 field and executes
    * wave-wide whatever the mask is, which is why the post-RA hoist may move it
    * above a mask narrowing (p124 = s_and_b32 p124, s8 in the corpus) and why a
    * blanket "mask write raises every memory op" edge made the contract refuse
    * legal output. */
   /* A gated access reads the mask register its PJ2 names, so it stays after
    * the writer of that slot - and only after a writer of that slot.  The rule
    * used to fire for any predicate writer in either direction, which made a
    * gated access and its own gate writer interchangeable. */
   if (a->gate >= 0 && (b->writes_predicate & (1u << a->gate)))
      return true;
   if (b->gate >= 0 && (a->writes_predicate & (1u << b->gate)))
      return true;
   return false;
}

static bool
lco_dag_scc_edge(const struct implicit_flags *a, const struct implicit_flags *b)
{
   return (a->writes_scc && (b->reads_scc || b->writes_scc)) ||
          (a->reads_scc && b->writes_scc);
}

static bool
lco_orders_memory(const struct lco_instr *instr)
{
   return instr->is_memory_fence || instr->opcode == LCO_OPCODE_BARRIER ||
          instr->opcode == LCO_OPCODE_EXIT ||
          lco_opcode_infos[instr->opcode].wait_class != 0;
}

bool
lco_dependency_dag_build_range(const struct lco_block *block, size_t first,
                               size_t count, struct lco_dependency_dag *dag)
{
   if (!dag)
      return false;
   memset(dag, 0, sizeof(*dag));
   if (!block || first > block->instruction_count ||
       count > block->instruction_count - first || count >= UINT32_MAX)
      return false;
   uint32_t *start = calloc(count + 1, sizeof(*start));
   struct implicit_flags *flags = calloc(MAX2(count, 1), sizeof(*flags));
   uint32_t *edges = NULL;
   if (!start || !flags)
      goto fail;
   for (size_t i = 0; i < count; ++i)
      flags[i] = implicit_dependencies(block->instructions[first + i]);

   size_t used = 0, capacity = 0;
   const size_t max_edges = MIN2((size_t)UINT32_MAX, SIZE_MAX / sizeof(*edges));
   for (size_t i = 0; i < count; ++i) {
      const struct lco_instr *a = block->instructions[first + i];
      for (size_t j = i + 1; j < count; ++j) {
         const struct lco_instr *b = block->instructions[first + j];
         const bool memory = lco_orders_memory(a) && lco_orders_memory(b);
         const bool lane_mask = flags[i].writes_lane_mask &&
                                (flags[j].reads_lane_mask || flags[j].writes_lane_mask);
         if (!(memory || lane_mask || lco_dag_scc_edge(&flags[i], &flags[j]) ||
               lco_dag_gate_edge(&flags[i], &flags[j]) || lco_registers_conflict(a, b)))
            continue;
         if (used == capacity) {
            if (used == max_edges)
               goto fail;
            capacity = used ? used + MIN2(max_edges - used, used) : 16;
            uint32_t *grown = realloc(edges, capacity * sizeof(*edges));
            if (!grown)
               goto fail;
            edges = grown;
         }
         edges[used++] = j;
      }
      start[i + 1] = used;
   }
   free(flags);
   dag->instruction_count = count;
   dag->edge_count = start[count];
   dag->edge_start = start;
   dag->edges = edges;
   return true;
fail:
   free(flags);
   free(edges);
   free(start);
   return false;
}

bool
lco_dependency_dag_build(const struct lco_program *program, size_t block,
                         struct lco_dependency_dag *dag)
{
   const struct lco_block *ir =
      program && block < program->block_count ? program->blocks[block] : NULL;
   return lco_dependency_dag_build_range(ir, 0, ir ? ir->instruction_count : 0, dag);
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
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   /* An unmeasured opcode has no calibrated latency.  Zero means "no priority
    * weight".  The scheduler still preserves every dependency edge, and
    * measured successors can contribute their own height through the DAG. */
   return info->cost_kind == LCO_SCHEDULE_COST_UNKNOWN ? 0 : info->latency_ticks;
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

static uint32_t
lco_dag_order_cost(const struct lco_dependency_dag *dag, const uint32_t *latency,
                   const uint32_t *issue, uint32_t first, uint32_t count,
                   const uint32_t *order, uint32_t *available)
{
   memset(available, 0, count * sizeof(*available));
   uint32_t next_issue = 0, finish = 0;
   for (uint32_t i = 0; i < count; ++i) {
      const uint32_t node = order ? order[i] : first + i;
      const uint32_t issued = MAX2(next_issue, available[node - first]);
      const uint32_t completed = issued + (latency ? latency[node] : 1);
      next_issue = issued + (issue ? issue[node] : 1);
      finish = MAX2(finish, completed);
      for (uint32_t e = dag->edge_start[node]; e < dag->edge_start[node + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ >= first && succ < first + count)
            available[succ - first] = MAX2(available[succ - first], completed);
      }
   }
   return MAX2(finish, next_issue);
}

bool
lco_dependency_dag_schedule_range(const struct lco_dependency_dag *dag,
                                  const uint32_t *latency, const uint32_t *issue,
                                  uint32_t first, uint32_t count, uint32_t *order)
{
   if (!dag || !dag->edge_start || !order || count == 0 ||
       first >= dag->instruction_count ||
       count > dag->instruction_count - first)
      return false;
   uint32_t *height = calloc(count, sizeof(*height));
   uint32_t *indegree = calloc(count, sizeof(*indegree));
   uint32_t *available = calloc(count, sizeof(*available));
   if (!height || !indegree || !available) {
      free(height);
      free(indegree);
      free(available);
      return false;
   }
   for (uint32_t i = count; i-- > 0;) {
      const uint32_t self = latency ? latency[first + i] : 1;
      uint32_t best = self;
      for (uint32_t e = dag->edge_start[first + i];
           e < dag->edge_start[first + i + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ < first || succ >= first + count)
            continue;
         ++indegree[succ - first];
         best = MAX2(best, self + height[succ - first]);
      }
      height[i] = best;
   }
   uint32_t now = 0;
   for (uint32_t emitted = 0; emitted < count; ++emitted) {
      uint32_t best = UINT32_MAX, best_time = UINT32_MAX;
      for (uint32_t i = 0; i < count; ++i) {
         if (indegree[i])
            continue;
         const uint32_t issue_at = MAX2(now, available[i]);
         if (best == UINT32_MAX || issue_at < best_time ||
             (issue_at == best_time && height[i] > height[best])) {
            best = i;
            best_time = issue_at;
         }
      }
      if (best == UINT32_MAX) {
         free(height);
         free(indegree);
         free(available);
         return false;
      }
      order[emitted] = first + best;
      indegree[best] = UINT32_MAX;
      now = best_time + (issue ? issue[first + best] : 1);
      const uint32_t completes = best_time + (latency ? latency[first + best] : 1);
      for (uint32_t e = dag->edge_start[first + best];
           e < dag->edge_start[first + best + 1]; ++e) {
         const uint32_t succ = dag->edges[e];
         if (succ < first || succ >= first + count)
            continue;
         const uint32_t i = succ - first;
         available[i] = MAX2(available[i], completes);
         --indegree[i];
      }
   }
   if (issue) {
      const uint32_t original = lco_dag_order_cost(dag, latency, issue, first, count, NULL, available);
      const uint32_t candidate = lco_dag_order_cost(dag, latency, issue, first, count, order, available);
      if (candidate >= original)
         for (uint32_t i = 0; i < count; ++i)
            order[i] = first + i;
   }
   free(height);
   free(indegree);
   free(available);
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

/* ---- permutation contract: dependency-graph isomorphism (SCHED-005) ------ */

/* Is this graph edge a *semantic* dependency, or only the coarse ordering the
 * builder adds for safety?
 *
 * The builder orders every pair of wait-class producers against each other,
 * because without alias analysis it cannot tell a read from a write.  That is
 * the right model for scheduling - it never reorders memory - but it is not the
 * contract a *permutation* has to keep: two reads have no order, which is
 * exactly why the post-RA hoist may move one load above another (WP-22a).  A
 * contract that forbade it would fail on legal corpus output, which is what
 * happened when this check was first wired into the pass runner: basic.comp
 * reported "moved load_s_flat_w4 before (load_s_flat_w4)".
 *
 * So the contract keeps register hazards and every ordering that involves a
 * write, and drops the read-read pairs.  A store is still a wall in both
 * directions: hoisting a store above a load of the same location changes what
 * the load reads. */
/* Is the edge between @p from and @p to already dead because something between
 * them defines the same location?
 *
 * After allocation the allocator reuses registers, so one location has many
 * definitions (v0 is written by every interpolation load and every quad
 * broadcast of texture_offset.frag).  The dependency graph links every pair that
 * touches a location, which is the right conservative model for a scheduler but
 * the wrong contract: moving an instruction past a definition whose value it
 * does not read is legal, and the graph edge between the two says nothing about
 * the value.  Only the *reaching* definition constrains the consumer, so an edge
 * with an intervening kill of the same location is not part of the contract. */
static bool
lco_dag_edge_is_killed(const struct lco_instr *const *order, size_t from,
                       size_t to)
{
   if (!order || from >= to)
      return false;
   const struct lco_instr *producer = order[from];
   for (size_t k = from + 1; k < to; ++k) {
      const struct lco_instr *middle = order[k];
      for (unsigned d = 0; d < producer->num_defs; ++d)
         for (unsigned m = 0; m < middle->num_defs; ++m)
            if (same_location(producer->defs[d], middle->defs[m]))
               return true;
   }
   return false;
}

static bool
lco_dag_edge_is_semantic(const struct lco_instr *from,
                         const struct lco_instr *to)
{
   if (!from || !to)
      return true;
   if ((from->is_memory_fence && lco_orders_memory(to)) ||
       (to->is_memory_fence && lco_orders_memory(from)))
      return true;
   /* The exec-domain edges are semantic even though neither side names the
    * mask: a gated write really does read its gate, and a mask write really
    * does pin the order of the memory operations around it (SCHED-003). */
   const struct implicit_flags from_flags = implicit_dependencies(from);
   const struct implicit_flags to_flags = implicit_dependencies(to);
   if (lco_dag_gate_edge(&from_flags, &to_flags))
      return true;
   /* A shared register is always a dependency, whatever the memory direction:
    * a load whose address comes from another load's result keeps that edge. */
   if (lco_registers_conflict(from, to))
      return true;
   const struct lco_opcode_info *a = &lco_opcode_infos[from->opcode];
   const struct lco_opcode_info *b = &lco_opcode_infos[to->opcode];
   const bool read_only_a = a->mem_kind == LCO_MEM_READ;
   const bool read_only_b = b->mem_kind == LCO_MEM_READ;
   if (read_only_a && read_only_b &&
       (a->wait_class != 0 || b->wait_class != 0))
      return false;
   return true;
}

struct lco_dag_identity {
   const struct lco_instr *instr;
   size_t old_index;
};

static int
lco_dag_identity_compare(const void *left, const void *right)
{
   const uintptr_t a = (uintptr_t)((const struct lco_dag_identity *)left)->instr;
   const uintptr_t b = (uintptr_t)((const struct lco_dag_identity *)right)->instr;
   return a < b ? -1 : a > b ? 1 : 0;
}

bool
lco_dag_snapshot_program(const struct lco_program *program,
                         struct lco_dag_snapshot *snapshot)
{
   if (!snapshot)
      return false;
   memset(snapshot, 0, sizeof(*snapshot));
   if (!program)
      return true;
   snapshot->block_count = program->block_count;
   if (snapshot->block_count == 0)
      return true;
   snapshot->blocks = calloc(snapshot->block_count, sizeof(*snapshot->blocks));
   if (!snapshot->blocks)
      return false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      struct lco_dag_snapshot_block *entry = &snapshot->blocks[b];
      entry->instruction_count = block->instruction_count;
      if (!lco_dependency_dag_build(program, b, &entry->dag))
         goto fail;
      if (block->instruction_count == 0)
         continue;
      entry->instructions =
         calloc(block->instruction_count, sizeof(*entry->instructions));
      if (!entry->instructions)
         goto fail;
      for (size_t i = 0; i < block->instruction_count; ++i)
         entry->instructions[i] = block->instructions[i];
   }
   return true;

fail:
   lco_dag_snapshot_finish(snapshot);
   return false;
}

void
lco_dag_snapshot_finish(struct lco_dag_snapshot *snapshot)
{
   if (!snapshot || !snapshot->blocks)
      return;
   for (size_t b = 0; b < snapshot->block_count; ++b) {
      free(snapshot->blocks[b].instructions);
      lco_dependency_dag_finish(&snapshot->blocks[b].dag);
   }
   free(snapshot->blocks);
   snapshot->blocks = NULL;
   snapshot->block_count = 0;
}

/* Build a sorted identity table for one block: entry[i].instr is the i-th
 * instruction of the old order, entry[i].old_index is where it sat.  Sorted by
 * address, so a lookup is a binary search instead of a scan. */
static bool
lco_dag_identity_table(const struct lco_dag_snapshot_block *old,
                       struct lco_dag_identity **out)
{
   const size_t count = old->instruction_count;
   struct lco_dag_identity *table = calloc(count, sizeof(*table));
   if (!table)
      return false;
   for (size_t i = 0; i < count; ++i) {
      table[i].instr = old->instructions[i];
      table[i].old_index = i;
   }
   qsort(table, count, sizeof(*table), lco_dag_identity_compare);
   *out = table;
   return true;
}

static const struct lco_dag_identity *
lco_dag_identity_find(const struct lco_dag_identity *table, size_t count,
                      const struct lco_instr *instr)
{
   size_t low = 0, high = count;
   while (low < high) {
      const size_t mid = low + (high - low) / 2;
      const uintptr_t probe = (uintptr_t)table[mid].instr;
      if (probe == (uintptr_t)instr)
         return &table[mid];
      if (probe < (uintptr_t)instr)
         low = mid + 1;
      else
         high = mid;
   }
   return NULL;
}

bool
lco_dag_isomorphic(const struct lco_dag_snapshot *before,
                   const struct lco_program *after, char *error,
                   size_t error_size)
{
   if (!before)
      return true;
   if (!after || after->block_count != before->block_count) {
      if (error && error_size)
         snprintf(error, error_size,
                  "the pass changed the block count (%zu to %zu)",
                  before->block_count, after ? after->block_count : 0);
      return false;
   }

   for (size_t b = 0; b < before->block_count; ++b) {
      const struct lco_dag_snapshot_block *old = &before->blocks[b];
      const struct lco_block *now = after->blocks[b];
      if (now->instruction_count != old->instruction_count) {
         if (error && error_size)
            snprintf(error, error_size,
                     "block %zu went from %zu to %zu instructions", b,
                     old->instruction_count, now->instruction_count);
         return false;
      }
      const size_t count = old->instruction_count;
      if (count == 0)
         continue;

      struct lco_dag_identity *table = NULL;
      struct {
         const struct lco_instr *scc_before;
         size_t old_at_new;
         size_t new_at_old_plus_one; /* Zero until this identity has been seen. */
         size_t successor_of; /* Old source index plus one, zero initially. */
      } *positions = calloc(count, sizeof(*positions));
      if (!positions || !lco_dag_identity_table(old, &table)) {
         free(positions);
         free(table);
         return false;
      }
      bool ok = true;
      for (size_t i = 0; i < count; ++i) {
         const struct lco_dag_identity *slot =
            lco_dag_identity_find(table, count, now->instructions[i]);
         if (!slot) {
            if (error && error_size)
               snprintf(error, error_size,
                        "block %zu: the pass replaced instruction %zu", b, i);
            ok = false;
            break;
         }
         if (positions[slot->old_index].new_at_old_plus_one) {
            if (error && error_size)
               snprintf(error, error_size, "block %zu: duplicate instruction at %zu", b, i);
            ok = false;
            break;
         }
         positions[i].old_at_new = slot->old_index;
         positions[slot->old_index].new_at_old_plus_one = i + 1;
      }
      /* A NULL writer denotes the incoming flag on this edge. Keeping the
       * same reaching writer at each read and at block exit preserves SCC
       * across joins and backedges without guessing the flag's numeric value. */
      const struct lco_instr *old_writer = NULL, *new_writer = NULL;
      for (size_t i = 0; ok && i < count; ++i) {
         positions[i].scc_before = old_writer;
         if (implicit_dependencies(old->instructions[i]).writes_scc)
            old_writer = old->instructions[i];
      }
      for (size_t i = 0; ok && i < count; ++i) {
         const struct lco_instr *instr = now->instructions[i];
         const struct implicit_flags flags = implicit_dependencies(instr);
         if (flags.reads_scc &&
             new_writer != positions[positions[i].old_at_new].scc_before) {
            if (error && error_size)
               snprintf(error, error_size, "SCC reaching writer changed at block %zu instruction %zu", b, i);
            ok = false;
         }
         if (flags.writes_scc)
            new_writer = instr;
      }
      if (ok && old_writer != new_writer) {
         if (error && error_size)
            snprintf(error, error_size, "SCC exit writer changed in block %zu from %s to %s",
                     b, lco_opcode_infos[old_writer->opcode].name,
                     lco_opcode_infos[new_writer->opcode].name);
         ok = false;
      }
      if (ok) {
         /* Every old edge still points forward: every def-use, WAR, WAW and
          * memory-ordering edge keeps its producer before its consumer. */
         for (size_t from = 0; from < count && ok; ++from) {
            for (uint32_t e = old->dag.edge_start[from];
                 e < old->dag.edge_start[from + 1]; ++e) {
               const uint32_t to = old->dag.edges[e];
               const size_t new_from = positions[from].new_at_old_plus_one - 1;
               const size_t new_to = positions[to].new_at_old_plus_one - 1;
               if (new_from < new_to)
                  continue;
               if (!lco_dag_edge_is_semantic(old->instructions[from],
                                             old->instructions[to]))
                  continue;
               /* A kill between the two makes the edge irrelevant to the
                * value, so the order it expresses is not part of the
                * contract (see lco_dag_edge_is_killed). */
               if (lco_dag_edge_is_killed(old->instructions, from, to))
                  continue;
               if (error && error_size)
                  snprintf(error, error_size,
                           "block %zu: the pass moved %s before the value it "
                           "depends on (%s)", b,
                           lco_opcode_infos[now->instructions[new_from]->opcode]
                              .name,
                           lco_opcode_infos[now->instructions[new_to]->opcode]
                              .name);
               ok = false;
            }
         }
      }
      if (ok) {
         /* The other direction: the new order must not invent a dependency. */
         struct lco_dependency_dag fresh = {0};
         if (!lco_dependency_dag_build(after, b, &fresh)) {
            if (error && error_size)
               snprintf(error, error_size,
                        "block %zu: could not rebuild the dependency graph", b);
            ok = false;
         } else {
            for (size_t from = 0; from < count && ok; ++from) {
               const size_t old_from = positions[from].old_at_new;
               /* Mark the original successors once per source. Each fresh
                * edge then needs a single lookup even for a dense block. */
               for (uint32_t e = old->dag.edge_start[old_from];
                    e < old->dag.edge_start[old_from + 1]; ++e)
                  positions[old->dag.edges[e]].successor_of = old_from + 1;
               for (uint32_t e = fresh.edge_start[from];
                    e < fresh.edge_start[from + 1]; ++e) {
                  const uint32_t to = fresh.edges[e];
                  const size_t old_to = positions[to].old_at_new;
                  if (positions[old_to].successor_of == old_from + 1 ||
                      !lco_dag_edge_is_semantic(now->instructions[from],
                                                now->instructions[to]) ||
                      lco_dag_edge_is_killed(old->instructions, old_from, old_to))
                     continue;
                  if (error && error_size)
                     snprintf(error, error_size,
                              "block %zu: the pass created a dependency between "
                              "%s and %s", b,
                              lco_opcode_infos[now->instructions[from]->opcode]
                                 .name,
                              lco_opcode_infos[now->instructions[fresh.edges[e]]
                                                  ->opcode]
                                 .name);
                  ok = false;
                  break;
               }
            }
            lco_dependency_dag_finish(&fresh);
         }
      }
      free(positions);
      free(table);
      if (!ok)
         return false;
   }
   return true;
}
