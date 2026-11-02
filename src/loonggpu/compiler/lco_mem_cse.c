/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Resource-root load reuse.
 *
 * The descriptor fetches the selector emits all read the driver-built resource
 * root: a load_s_flat_w4 whose two address sources are the fixed root registers.
 * The driver builds that region and never exposes it to the application, so no
 * store a shader can issue writes it (see lco_abi.h) - the read is invariant
 * across every other operation, and two of them are the same value.
 *
 * The duplicates are real: a shader that nests its control flow fetches the
 * same root words once per level, because a store sits between the levels and
 * nothing may be assumed about a store and a *generic* load.  The root load is
 * not generic.
 *
 * The pass exists on its own because value numbering folds single-definition
 * instructions, and the four-word fetch defines four registers at once.
 * Teaching the general machinery about multi-definition entries would change
 * every key and every fold; this pass only touches the shape the contract
 * covers, and a mismatch costs nothing but a missed fold.
 *
 * The scope is the dominator tree: an entry is visible below the block that made
 * it and invisible to its siblings, which is exactly the region where the
 * earlier load has executed. */

#include "lco_flags.h"
#include "lco_cfg.h"
#include "lco_liveness.h"
#include "lco_passes.h"

#include <stdlib.h>
#include <string.h>


/* Whether the entry's definition is still needed after this position.  When it
 * is, folding a use here adds no live range at all: the value is already live,
 * so the fold is free however far away the representative sits.  Otherwise the
 * fold keeps the value alive longer, and the block has to have room for it -
 * the same trade value numbering makes, and the reason this pass needs a
 * budget. */
static bool
still_live_after(const struct lco_live_ranges *ranges, uint32_t temp,
                 uint32_t block, uint32_t instr)
{
   if (!ranges || !ranges->resolvable || temp >= ranges->temp_count)
      return false;
   for (uint32_t r = 0; r < ranges->count[temp]; ++r) {
      const struct lco_live_range *range =
         &ranges->ranges[ranges->start[temp] + r];
      if (range->end_block > block ||
          (range->end_block == block && range->end_instr > instr))
         return true;
   }
   return false;
}

struct root_entry {
   uint32_t key;
   /* Which write generation of *its own space* the entry was made in: a load is
    * only the same value as the entry while nothing has written that space
    * since.  The resource-root load ignores this, because nothing can write
    * that window. */
   unsigned generation;
   bool root;
   unsigned num_defs;
   struct lco_index defs[LCO_MAX_DEFS];
   struct lco_index srcs[LCO_MAX_SRCS];
   unsigned num_srcs;
};

struct root_cse {
   struct root_entry *entries;
   size_t count;
   size_t capacity;
   unsigned folded;
   /* One generation over all writes.  The space an effect lands in is modelled
    * (see lco_mem_space) but the counter is deliberately not split per space:
    * a load that reaches across a write to another space keeps a value alive
    * past its first use, and the allocator and the wait pass pay more for that
    * than the second fetch costs. */
   unsigned generation;
};

/* The whole shape of the load, so two loads match only when they read the same
 * words: opcode, both address registers and the immediate offset. */
static uint32_t
root_load_key(const struct lco_instr *instr)
{
   uint32_t key = (uint32_t)instr->opcode * 16777619u;
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      key = (key ^ (uint32_t)instr->srcs[s].kind) * 16777619u;
      key = (key ^ (uint32_t)instr->srcs[s].value) * 16777619u;
   }
   return key;
}

/* A pure memory read: an opcode the model says only reads.  The resource-root
 * shape is the special case whose address is the fixed root pair and
 * everything else immediate. */
static bool
read_load(const struct lco_instr *instr)
{
   if (lco_opcode_infos[instr->opcode].mem_kind != LCO_MEM_READ ||
       instr->num_defs == 0 || instr->num_srcs == 0)
      return false;
   /* A texture fetch is a read with a side effect: the implicit LOD comes from
    * the derivatives of the coordinates, so the fetch samples at a rate the
    * surrounding code decides.  Folding two fetches would drop the second one's
    * gradient evaluation and change what it sampled, and nothing here models
    * the sampler's rate selection - so the pass does not touch that space. */
   return lco_opcode_infos[instr->opcode].mem_space != LCO_MEM_SPACE_TEXTURE;
}

/* One counter over all writes, and an entry is only the same value while the
 * counter has not moved.
 *
 * The space a write lands in is modelled (lco_mem_space) and a load that names
 * a space no write has touched really is the same value, but the reuse pass
 * does not act on that: the value such a reach keeps alive outlives its first
 * use, and the allocator and the wait pass pay more for that than the second
 * fetch costs.  The space model stays, because the hazard and wait passes ask
 * about effects rather than about bytes. */
static void
advance_write_generation(struct root_cse *cse, const struct lco_instr *instr)
{
   (void)instr;
   ++cse->generation;
}

/* A load from the root: a flat scalar fetch whose address is the fixed root
 * pair, with everything else immediate. */
static bool
root_load(const struct lco_instr *instr)
{
   if (instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W4 &&
       instr->opcode != LCO_OPCODE_LOAD_S_FLAT_W8)
      return false;
   if (instr->num_srcs < 2 || instr->num_defs == 0)
      return false;
   for (unsigned s = 0; s < 2; ++s)
      if (instr->srcs[s].kind != LCO_INDEX_FIXED ||
          instr->srcs[s].reg_class != LCO_REG_SGPR)
         return false;
   for (unsigned s = 2; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind != LCO_INDEX_CONSTANT)
         return false;
   return true;
}

static bool
same_sources(const struct lco_instr *instr, const struct root_entry *entry)
{
   if (instr->num_srcs != entry->num_srcs)
      return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind != entry->srcs[s].kind ||
          instr->srcs[s].reg_class != entry->srcs[s].reg_class ||
          instr->srcs[s].value != entry->srcs[s].value)
         return false;
   return true;
}

/* An instruction that writes a *fixed* register.
 *
 * A fixed operand names a physical location, not a value: once something
 * redefines that register, a load that read through it no longer reads the
 * same words, even though its source list is unchanged.  The generation
 * counter otherwise tracks memory writes only, so two buffer fetches with the
 * same fixed address pair and a redefinition in between would fold into one,
 * leaving the second fetch's consumer with the first fetch's bytes.  Temps are
 * single-definition at this point in the pipeline, so only fixed definitions
 * can do this. */
static bool
defines_fixed(const struct lco_instr *instr)
{
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].kind == LCO_INDEX_FIXED)
         return true;
   return false;
}

static bool
root_visit(struct lco_program *program, uint32_t block, const uint32_t *children,
           const uint32_t *children_start, struct root_cse *cse,
           const struct lco_live_ranges *ranges, unsigned max_demand)
{
   const size_t mark = cse->count;
   const unsigned generation_at_entry = cse->generation;
   struct lco_block *blk = program->blocks[block];
   for (size_t i = 0; i < blk->instruction_count;) {
      struct lco_instr *instr = blk->instructions[i];
      if (defines_fixed(instr)) {
         /* A fixed definition is a physical write to the register a cached
          * load may have read through: same invalidation as a store, for the
          * registers rather than for memory.  Root entries keep their
          * exemption (their window is not writable), and the bump is undone
          * when the block returns like the store bump. */
         advance_write_generation(cse, instr);
      }
      if (lco_opcode_infos[instr->opcode].mem_kind & LCO_MEM_WRITE) {
         /* A write may have changed any bytes a cached load read, so the
          * entries made before it are not the same value any more: the counter
          * moves and every non-root entry keeps the generation it was made in,
          * which no longer equals the current one.  The resource-root entries
          * survive: that window is not writable.  The bump is undone when this
          * block returns, so a sibling path keeps its entries. */
         advance_write_generation(cse, instr);
         ++i;
         continue;
      }
      if (!read_load(instr)) {
         ++i;
         continue;
      }
      const uint32_t key = root_load_key(instr);
      struct root_entry *found = NULL;
      for (size_t e = 0; e < cse->count; ++e) {
         if (cse->entries[e].key == key &&
             same_sources(instr, &cse->entries[e]) &&
             (cse->entries[e].root ||
              cse->entries[e].generation == cse->generation)) {
            found = &cse->entries[e];
            break;
         }
      }
      if (!found) {
         if (cse->count == cse->capacity) {
            const size_t capacity = cse->capacity ? cse->capacity * 2 : 16;
            struct root_entry *grown =
               realloc(cse->entries, capacity * sizeof(*grown));
            if (!grown)
               return false;
            cse->entries = grown;
            cse->capacity = capacity;
         }
         struct root_entry *entry = &cse->entries[cse->count++];
         entry->key = key;
         entry->root = root_load(instr);
         entry->generation = cse->generation;
         entry->num_defs = instr->num_defs;
         entry->num_srcs = instr->num_srcs;
         memcpy(entry->defs, instr->defs, instr->num_defs * sizeof(*instr->defs));
         memcpy(entry->srcs, instr->srcs, instr->num_srcs * sizeof(*instr->srcs));
         ++i;
         continue;
      }
      if (found->num_defs != instr->num_defs) {
         ++i;
         continue;
      }
      /* A fold that only keeps an already-live value alive is free; any
       * other fold extends a live range and has to fit the block budget. */
      bool free_fold = false;
      for (unsigned d = 0; d < found->num_defs && !free_fold; ++d)
         if (found->defs[d].kind == LCO_INDEX_TEMP)
            free_fold = still_live_after(ranges, found->defs[d].value,
                                          (uint32_t)block, (uint32_t)i);
      const bool demand_ok =
         !ranges ||
         lco_live_ranges_block_demand(ranges, block) + instr->num_defs <=
            max_demand;
      if (!free_fold && !demand_ok) {
         ++i;
         continue;
      }
      /* Every use of this load's words reads the ones already in
       * registers.  A use may not exist yet - the pass runs before the block
       * is finished - so recording the mapping on the instruction's own defs
       * is what carries it forward: the uses that appear later read the
       * earlier registers directly. */
      for (unsigned d = 0; d < instr->num_defs; ++d)
         (void)lco_program_replace_temp_uses(program, instr->defs[d],
                                              found->defs[d]);
      lco_block_remove_instr_at(blk, i);
      free(instr);
      ++cse->folded;
   }

   for (uint32_t c = children_start[block]; c < children_start[block + 1]; ++c)
      if (!root_visit(program, children[c], children, children_start, cse,
                     ranges, max_demand))
         return false;

   cse->count = mark;
   cse->generation = generation_at_entry;
   return true;
}

bool
lco_cse_pure_loads(struct lco_program *program)
{
   if (!program || program->block_count == 0)
      return true;

   struct lco_cfg cfg;
   if (!lco_cfg_build(program, &cfg))
      return false;
   bool ok = cfg.resolvable && lco_cfg_compute_idom(&cfg);
   uint32_t *children = NULL;
   uint32_t *children_start = NULL;
   struct root_cse cse = {0};
   const struct lco_live_ranges *ranges = lco_program_live_ranges(program);
   const char *demand_env = getenv("LCO_LOAD_CSE_MAX_DEMAND");
   unsigned max_demand = demand_env ? (unsigned)strtoul(demand_env, NULL, 10)
                                   : 200;
   if (!max_demand)
      max_demand = 200;
   if (ok) {
      children_start = calloc(program->block_count + 1, sizeof(*children_start));
      children = calloc(program->block_count, sizeof(*children));
      uint32_t *cursor = calloc(program->block_count, sizeof(*cursor));
      ok = children_start && children && cursor;
      if (ok) {
         for (size_t b = 1; b < program->block_count; ++b) {
            const uint32_t parent = cfg.idom[b];
            if (parent < program->block_count)
               ++children_start[parent + 1];
         }
         for (size_t b = 0; b + 1 < program->block_count + 1; ++b)
            children_start[b + 1] += children_start[b];
         for (size_t b = 1; b < program->block_count; ++b) {
            const uint32_t parent = cfg.idom[b];
            if (parent < program->block_count)
               children[children_start[parent] + cursor[parent]++] = (uint32_t)b;
         }
      }
      free(cursor);
      if (ok)
         ok = root_visit(program, 0, children, children_start, &cse, ranges,
                        max_demand);
   }
   free(cse.entries);
   free(children);
   free(children_start);
   lco_cfg_finish(&cfg);
   if (!ok) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   if (cse.folded)
      lco_program_invalidate_live_ranges(program);
   if (cse.folded && lco_flag_value(LCO_FLAG_VN_STATS))
      fprintf(stderr, "root-load: folded %u duplicate fetch(es)%c", cse.folded,
              10);
   return true;
}
