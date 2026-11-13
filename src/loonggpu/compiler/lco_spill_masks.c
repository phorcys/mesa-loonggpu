/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_abi.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

static bool
lco_opcode_clobbers_lane_masks(enum lco_opcode opcode, bool samples,
                                bool flat)
{
   const uint8_t clobber = lco_opcode_infos[opcode].lane_mask_clobber;
   /* This selects early scalar parking. The final physical pass protects
    * live predicates across memory independently of these tuning switches. */
   if (clobber == LCO_LANE_MASK_CLOBBER_BUFFER)
      return true;
   if (samples && clobber == LCO_LANE_MASK_CLOBBER_SAMPLER)
      return true;
   /* The flat/global family is out of the model by default, so
    * LOONG_MASK_HAZARD_FLAT=1 is the switch that admits it.  A flat access can
    * therefore be missing from the hazard scan, and helper-lane / WQM masks are
    * not covered either. */
   if (flat && clobber == LCO_LANE_MASK_CLOBBER_FLAT)
      return true;
   return false;
}


/* Compute normally uses LDS for mask capacity. Defer physical preservation
 * there to the pass which also sees spill-generated memory instructions. */
static bool
lco_program_clobbers_lane_masks(const struct lco_program *program,
                                enum lco_opcode opcode, bool samples,
                                bool flat)
{
   if (program->stage == MESA_SHADER_COMPUTE &&
       lco_opcode_infos[opcode].lane_mask_clobber ==
          LCO_LANE_MASK_CLOBBER_BUFFER)
      return false;
   return lco_opcode_clobbers_lane_masks(opcode, samples, flat);
}


/* Lane-mask spill following the ACO linear-scan reload-at-use scheme.
 * The LG200 lane-mask pool holds four registers (p0-p3); when a
 * program needs more simultaneously, the furthest-live mask is saved to an
 * ordinary scalar register right after its definition and reloaded before
 * every use with plain s_mov_b32 moves.  Scalar moves carry the mask value
 * regardless of the executing lane mask, so a mask defined in one exec
 * region survives into another one bit-for-bit. */

struct lco_mask_spill_use {
   size_t block;
   size_t instr;
   unsigned src;
   /* Stable pointer to the use instruction.  A batch spill inserts
    * instructions before later masks are rewritten, so the block-local index
    * above goes stale; the pointer does not, because insertion never frees or
    * moves an lco_instr. */
   struct lco_instr *instruction;
};


/* Saved lane masks can share one scalar register as long as their live
 * spans do not overlap: each save/reload pair must complete before the next
 * save overwrites the slot.  Sharing keeps a shader with dozens of hazard
 * masks from spending a scalar register per mask, which is what pushes the
 * program past the eight-bit VGPR destination field. */
struct lco_lane_spill_slot {
   uint32_t temp;
   size_t start;
   size_t end;
   size_t start_block;
   size_t end_block;
};

#define LCO_LANE_SPILL_INLINE_SLOTS 16

struct lco_lane_spill_slots {
   struct lco_lane_spill_slot inline_slots[LCO_LANE_SPILL_INLINE_SLOTS];
   struct lco_lane_spill_slot *slots;
   size_t count;
   size_t capacity;
};

static bool
lco_lane_spill_slots_grow(struct lco_lane_spill_slots *slots,
                          size_t capacity_limit, bool *out_of_memory)
{
   *out_of_memory = false;
   if (slots->capacity >= capacity_limit)
      return false;

   size_t new_capacity = slots->capacity * 2;
   if (new_capacity < slots->capacity || new_capacity > capacity_limit)
      new_capacity = capacity_limit;
   struct lco_lane_spill_slot *new_slots =
      calloc(new_capacity, sizeof(*new_slots));
   if (!new_slots) {
      *out_of_memory = true;
      return false;
   }
   memcpy(new_slots, slots->slots, slots->count * sizeof(*new_slots));
   if (slots->slots != slots->inline_slots)
      free(slots->slots);
   slots->slots = new_slots;
   slots->capacity = new_capacity;
   return true;
}

static void
lco_lane_spill_slots_finish(struct lco_lane_spill_slots *slots)
{
   if (slots->slots != slots->inline_slots)
      free(slots->slots);
   /* Idempotent teardown: a second finish (or a finish after an early error)
    * must not free the inline array or a dangling heap block. */
   slots->slots = slots->inline_slots;
   slots->capacity = ARRAY_SIZE(slots->inline_slots);
   slots->count = 0;
}

static bool
lco_lane_spill_slots_refresh(const struct lco_program *program,
                             struct lco_lane_spill_slots *slots)
{
   if (!slots->count)
      return true;

   size_t *slot_indices = calloc(program->next_temp, sizeof(*slot_indices));
   if (!slot_indices)
      return false;
   size_t fixed_p1_slot = 0;
   for (size_t i = 0; i < slots->count; ++i) {
      if (slots->slots[i].temp == UINT32_MAX)
         fixed_p1_slot = i + 1;
      else {
         if (slots->slots[i].temp >= program->next_temp) {
            free(slot_indices);
            return false;
         }
         slot_indices[slots->slots[i].temp] = i + 1;
      }
      slots->slots[i].start = SIZE_MAX;
      slots->slots[i].end = 0;
      slots->slots[i].start_block = 0;
      slots->slots[i].end_block = 0;
   }

   size_t base = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const size_t pos = base + i;
         for (unsigned j = 0; j < instr->num_defs + instr->num_srcs; ++j) {
            const struct lco_index operand = j < instr->num_defs
               ? instr->defs[j] : instr->srcs[j - instr->num_defs];
            size_t index = 0;
            if (operand.kind == LCO_INDEX_TEMP && operand.value < program->next_temp)
               index = slot_indices[operand.value];
            else if (operand.kind == LCO_INDEX_FIXED &&
                     operand.reg_class == LCO_REG_LANE_MASK && operand.value == 0x7d)
               index = fixed_p1_slot;
            if (!index)
               continue;
            struct lco_lane_spill_slot *slot = &slots->slots[index - 1];
            if (pos < slot->start) {
               slot->start = pos;
               slot->start_block = b;
            }
            if (pos > slot->end) {
               slot->end = pos;
               slot->end_block = b;
            }
         }
      }
      base += block->instruction_count;
   }
   free(slot_indices);
   return true;
}

struct lco_mask_spill_def_site {
   size_t block;
   size_t instr;
   unsigned slot;
   struct lco_instr *instruction;
};


struct lco_mask_spill_live {
   uint32_t temp;
   /* First def site, kept for the cross-block liveness heuristics. */
   size_t def_block;
   size_t def_instr;
   size_t def_slot;
   struct lco_instr *def_instruction;
   /* Phi destinations have one definition per predecessor block; the
    * spill must shadow every one of them or paths through the earlier
    * definitions read a stale scalar. */
   struct lco_mask_spill_def_site *def_sites;
   size_t def_count;
   /* Geometric growth: appending one element at a time leaves an O(uses^2)
    * realloc chain for a mask with many uses. */
   size_t def_capacity;
   size_t use_count;
   size_t use_capacity;
   /* Saves inserted by this pass read the mask and therefore extend the
    * allocator's live range.  They are counted for peak pressure but are not
    * rewrite candidates, since rewriting a save would make it read its own
    * reload. */
   size_t save_use_count;
   size_t last_use;
   struct lco_mask_spill_use *uses;
};


static void
lco_mask_spill_lives_free(struct lco_mask_spill_live *lives,
                          size_t live_count)
{
   for (size_t k = 0; k < live_count; ++k) {
      free(lives[k].uses);
      free(lives[k].def_sites);
   }
   free(lives);
}

/* Prefix index for "is there a lane-mask-clobbering instruction in this
 * instruction range?".  Walking every instruction between a mask's definition
 * and use for every mask is O(masks x program) in the worst case; this makes
 * each range a pair of array reads. */
struct lco_clobber_index {
   size_t *base;
   int32_t *next;
   size_t total;
};

static void
lco_clobber_index_finish(struct lco_clobber_index *index)
{
   free(index->base);
   free(index->next);
   memset(index, 0, sizeof(*index));
}

static bool
lco_clobber_index_build(const struct lco_program *program, bool samples,
                        bool flat, struct lco_clobber_index *index)
{
   memset(index, 0, sizeof(*index));
   size_t total = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      total += program->blocks[b]->instruction_count;
   index->base = malloc((program->block_count + 1) * sizeof(*index->base));
   index->next = malloc((total + 1) * sizeof(*index->next));
   if (!index->base || !index->next) {
      lco_clobber_index_finish(index);
      return false;
   }
   index->total = total;
   index->base[0] = 0;
   for (size_t b = 0; b < program->block_count; ++b)
      index->base[b + 1] =
         index->base[b] + program->blocks[b]->instruction_count;
   index->next[total] = -1;
   size_t pos = total;
   for (size_t b = program->block_count; b-- > 0;) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = block->instruction_count; i-- > 0;) {
         --pos;
         index->next[pos] =
            lco_program_clobbers_lane_masks(program,
                                            block->instructions[i]->opcode,
                                            samples, flat)
               ? (int32_t)pos
               : index->next[pos + 1];
      }
   }
   return true;
}

static int32_t
lco_clobber_index_first(const struct lco_clobber_index *index, size_t start,
                        size_t end)
{
   if (start >= end)
      return -1;
   const int32_t pos = index->next[start];
   return pos >= 0 && (size_t)pos < end ? pos : -1;
}

static const char *
lco_clobber_index_name(const struct lco_program *program,
                       const struct lco_clobber_index *index, size_t pos)
{
   size_t lo = 0, hi = program->block_count;
   while (lo + 1 < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (index->base[mid] <= pos)
         lo = mid;
      else
         hi = mid;
   }
   const size_t i = pos - index->base[lo];
   return lco_opcode_infos[program->blocks[lo]->instructions[i]->opcode].name;
}




static bool
lco_mask_spill_collect(struct lco_program *program,
                       struct lco_mask_spill_live **lives,
                       size_t *live_count,
                       const uint32_t *spill_temps,
                       size_t spill_temp_count)
{
   size_t capacity = 0;
   *live_count = 0;
   /* temp -> (*lives)[index].  A linear search over all collected masks for
    * every operand would be O(instructions x masks). */
   size_t *live_index =
      program->next_temp ? calloc(program->next_temp, sizeof(*live_index))
                         : NULL;
   if (program->next_temp && !live_index)
      return false;
   size_t global = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP ||
                def.reg_class != LCO_REG_LANE_MASK ||
                def.value >= program->next_temp)
               continue;
            struct lco_mask_spill_live *live =
               live_index[def.value] ? &(*lives)[live_index[def.value] - 1]
                                     : NULL;
            if (!live) {
               if (*live_count == capacity) {
                  const size_t nc = capacity ? capacity * 2 : 16;
                  struct lco_mask_spill_live *nl =
                     realloc(*lives, nc * sizeof(*nl));
                  if (!nl) {
                     free(live_index);
                     return false;
                  }
                  *lives = nl;
                  capacity = nc;
               }
               live = &(*lives)[*live_count];
               memset(live, 0, sizeof(*live));
               live->temp = def.value;
               ++(*live_count);
               live_index[def.value] = *live_count;
            }
            if (!live->def_count) {
               live->def_block = b;
               live->def_instr = i;
               live->def_slot = d;
               live->def_instruction = instr;
            }
            if (live->def_count == live->def_capacity) {
               const size_t nc =
                  live->def_capacity ? live->def_capacity * 2 : 8;
               if (nc <= live->def_capacity ||
                   nc > SIZE_MAX / sizeof(*live->def_sites)) {
                  free(live_index);
                  return false;
               }
               struct lco_mask_spill_def_site *grown =
                  realloc(live->def_sites, nc * sizeof(*grown));
               if (!grown) {
                  free(live_index);
                  return false;
               }
               live->def_sites = grown;
               live->def_capacity = nc;
            }
            struct lco_mask_spill_def_site *site =
               &live->def_sites[live->def_count++];
            site->block = b;
            site->instr = i;
            site->slot = d;
            site->instruction = instr;
         }
         ++global;
      }
   }
   /* Second pass records uses. */
   global = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         /* A save inserted by this pass reads the mask it shadows.  Count it
          * for allocator pressure but keep it out of the rewrite-use list. */
         bool own_save = false;
         if ((instr->opcode == LCO_OPCODE_S_MOV_B32 ||
              instr->opcode == LCO_OPCODE_P_COPY) &&
             instr->num_defs == 1 &&
             instr->defs[0].kind == LCO_INDEX_TEMP &&
             instr->defs[0].reg_class == LCO_REG_SGPR) {
            for (size_t t = 0; t < spill_temp_count; ++t) {
               if (spill_temps[t] == instr->defs[0].value) {
                  own_save = true;
                  break;
               }
            }
         }
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            const struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP ||
                src.reg_class != LCO_REG_LANE_MASK)
               continue;
            const size_t index =
               src.value < program->next_temp ? live_index[src.value] : 0;
            if (!index)
               continue;
            struct lco_mask_spill_live *live = &(*lives)[index - 1];
            if (own_save) {
               ++live->save_use_count;
               continue;
            }
            if (live->use_count == live->use_capacity) {
               const size_t nc = live->use_capacity ? live->use_capacity * 2 : 8;
               if (nc <= live->use_capacity ||
                   nc > SIZE_MAX / sizeof(*live->uses)) {
                  free(live_index);
                  return false;
               }
               struct lco_mask_spill_use *grown =
                  realloc(live->uses, nc * sizeof(*grown));
               if (!grown) {
                  free(live_index);
                  return false;
               }
               live->uses = grown;
               live->use_capacity = nc;
            }
            struct lco_mask_spill_use *use =
               &live->uses[live->use_count++];
            use->block = b;
            use->instr = i;
            use->src = s;
            use->instruction = instr;
            live->last_use = global;
         }
         ++global;
      }
   }
   free(live_index);
   return true;
}


/* A lane mask defined by p_copy is a reload this pass inserted.  Spilling such
 * a value again is meaningless - it exists only to feed the use right after it,
 * so it cannot cross a clobbering instruction - and a reload of a reload would
 * grow the program without bound. */
static bool
lco_mask_spill_is_reload(const struct lco_mask_spill_live *live,
                         const uint32_t *spill_temps, size_t spill_temp_count)
{
   for (size_t t = 0; t < live->def_count; ++t) {
      const struct lco_instr *def = live->def_sites[t].instruction;
      if (!def || def->opcode != LCO_OPCODE_S_MOV_B32 || !def->num_srcs)
         continue;
      const struct lco_index src = def->srcs[0];
      if (src.kind != LCO_INDEX_TEMP)
         continue;
      for (size_t i = 0; i < spill_temp_count; ++i) {
         if (spill_temps[i] == src.value)
            return true;
      }
   }
   return false;
}


/* A hazard only exists while the mask register itself is the carrier of the
 * value: once this pass has copied the mask to a scalar register, the saved
 * copy survives the clobbering instruction and the reload before the use reads
 * the save rather than the register.  The save must come first, though: a save
 * that follows the clobbering instruction copies a cleared mask, so a mask
 * whose first save comes after the clobber still needs to be spilled. */
static bool
lco_mask_spill_saved_before_hazard(const struct lco_program *program,
                                   const struct lco_instr *instr,
                                   const uint32_t *spill_temps,
                                   size_t spill_temp_count)
{
   if (instr->num_defs != 1 || instr->num_srcs != 1 ||
       instr->opcode != LCO_OPCODE_P_COPY)
      return false;
   if (instr->defs[0].kind != LCO_INDEX_TEMP ||
       instr->defs[0].reg_class != LCO_REG_SGPR ||
       instr->srcs[0].kind != LCO_INDEX_TEMP ||
       instr->srcs[0].reg_class != LCO_REG_LANE_MASK)
      return false;
   for (size_t t = 0; t < spill_temp_count; ++t)
      if (spill_temps[t] == instr->defs[0].value)
         return true;
   return false;
}

/* Layout-order index of single-source lane-mask readers, by temporary.  The
 * hazard scan asks "where is this mask read for the first time" once per live
 * range; walking the whole program for every answer is O(ranges x
 * instructions) and was 11% of a large compile.  The index is built once per
 * analysis round, and the program is not modified while the analysis runs. */
struct lco_lane_reader {
   uint32_t block;
   uint32_t instr;
};

struct lco_lane_reader_index {
   size_t *offset; /* next_temp + 1 entries; readers of t sit in
                    * [offset[t], offset[t + 1]) */
   struct lco_lane_reader *readers;
};

static bool
lco_lane_reader_index_build(const struct lco_program *program,
                            struct lco_lane_reader_index *index)
{
   const size_t temps = program->next_temp;
   index->offset = calloc(temps + 1, sizeof(*index->offset));
   index->readers = NULL;
   if (!index->offset)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->num_srcs != 1 || instr->srcs[0].kind != LCO_INDEX_TEMP ||
             instr->srcs[0].reg_class != LCO_REG_LANE_MASK ||
             instr->srcs[0].value >= temps)
            continue;
         ++index->offset[instr->srcs[0].value + 1];
      }
   }
   for (size_t t = 0; t < temps; ++t)
      index->offset[t + 1] += index->offset[t];

   const size_t count = index->offset[temps];
   if (count) {
      index->readers = malloc(count * sizeof(*index->readers));
      if (!index->readers) {
         free(index->offset);
         index->offset = NULL;
         return false;
      }
   }

   size_t *cursor = calloc(temps ? temps : 1, sizeof(*cursor));
   if (!cursor) {
      free(index->readers);
      free(index->offset);
      index->offset = NULL;
      index->readers = NULL;
      return false;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->num_srcs != 1 || instr->srcs[0].kind != LCO_INDEX_TEMP ||
             instr->srcs[0].reg_class != LCO_REG_LANE_MASK ||
             instr->srcs[0].value >= temps)
            continue;
         const uint32_t t = instr->srcs[0].value;
         index->readers[index->offset[t] + cursor[t]++] =
            (struct lco_lane_reader){ .block = b, .instr = i };
      }
   }
   free(cursor);
   return true;
}

static void
lco_lane_reader_index_finish(struct lco_lane_reader_index *index)
{
   free(index->offset);
   free(index->readers);
   index->offset = NULL;
   index->readers = NULL;
}

/* First save of `live` in layout order, by global instruction index. */
static bool
lco_mask_spill_first_save(const struct lco_program *program,
                          const struct lco_lane_reader_index *readers,
                          const struct lco_mask_spill_live *live,
                          const uint32_t *spill_temps, size_t spill_temp_count,
                          size_t *block_out, size_t *instr_out)
{
   /* The index lists exactly the mask's readers in layout order, so the first
    * one the hazard check accepts IS the first save point. */
   if (!readers->offset || live->temp >= program->next_temp)
      return false;
   for (size_t r = readers->offset[live->temp];
        r < readers->offset[live->temp + 1]; ++r) {
      const struct lco_lane_reader pos = readers->readers[r];
      const struct lco_instr *instr =
         program->blocks[pos.block]->instructions[pos.instr];
      if (!lco_mask_spill_saved_before_hazard(program, instr, spill_temps,
                                              spill_temp_count))
         continue;
      *block_out = pos.block;
      *instr_out = pos.instr;
      return true;
   }
   return false;
}

/* True when some block in [lo_block, hi_block] can branch to a block at or
 * before hi_block, i.e. when a loop re-enters the interval.  Reusing a spill
 * slot compares global instruction indices, which is a total order only on a
 * loop-free stretch: inside a loop the old mask's use can run again after the
 * new mask's save, so the two ranges interleave in execution order even
 * though they do not overlap in layout order.  Refusing the reuse costs
 * another slot, never a wrong program. */
static bool
lco_spill_interval_has_back_edge(const struct lco_program *program,
                                 size_t lo_block, size_t hi_block)
{
   for (size_t b = lo_block;
        b <= hi_block && b < program->block_count; ++b) {
      uint32_t successors[2];
      if (!lco_block_successors(program, b, successors))
         continue;
      for (unsigned s = 0; s < 2; ++s) {
         if (successors[s] != UINT32_MAX && successors[s] <= hi_block)
            return true;
      }
   }
   return false;
}


/* Exact reachability behind the lane-mask slot reuse rule.
 *
 * A linear (layout) interval comparison, plus a rejection of spans that contain
 * a backward successor, is only an approximation: a save can still reach an
 * earlier reload through blocks OUTSIDE the span - block 5 jumping to block 7
 * and block 7 jumping back into block 3 is a path the span [2,5] never
 * inspects, because block 7 is not in it.  Reusing the slot there overwrites
 * the saved mask before its reload reads it, which is a wrong-answer bug rather
 * than a register-pressure regression.
 *
 * This answers the question the rule intends, over the real CFG: is any block
 * of the earlier value's interval reachable from the later value's first block?
 * Reachability through the block itself (a cycle) counts, so a self-loop back
 * into the same block is a conflict too.  Allocation failure reports "reaches",
 * which refuses the reuse instead of risking the program.
 */
bool
lco_spill_block_reaches_range(const struct lco_program *program,
                              size_t from_block, size_t lo_block,
                              size_t hi_block)
{
   if (!program || from_block >= program->block_count || lo_block > hi_block)
      return false;
   if (hi_block >= program->block_count)
      hi_block = program->block_count - 1;
   if (from_block >= lo_block && from_block <= hi_block)
      return true;

   const size_t count = program->block_count;
   bool *seen = calloc(count, sizeof(*seen));
   uint32_t *queue = malloc(count * sizeof(*queue));
   if (!seen || !queue) {
      free(seen);
      free(queue);
      return true;
   }
   size_t head = 0, tail = 0;
   seen[from_block] = true;
   queue[tail++] = (uint32_t)from_block;
   bool reaches = false;
   while (head < tail && !reaches) {
      uint32_t successors[2];
      if (!lco_block_successors(program, queue[head++], successors)) {
         reaches = true;
         break;
      }
      for (unsigned s = 0; s < 2; ++s) {
         const uint32_t next = successors[s];
         if (next == UINT32_MAX || next >= count || seen[next])
            continue;
         if (next >= lo_block && next <= hi_block) {
            reaches = true;
            break;
         }
         seen[next] = true;
         queue[tail++] = next;
      }
   }
   free(seen);
   free(queue);
   return reaches;
}


/* Recompute the block-local instruction indices of a live mask from the
 * instruction pointers recorded when liveness was collected.  A batch spill
 * inserts save/reload instructions between one mask's rewrite and the next, so
 * the indices captured by the original analysis are stale by the time a later
 * mask is rewritten; the pointers stay valid because insertion never frees or
 * moves an lco_instr.  A pointer that is no longer in its block means the mask
 * was rewritten while the analysis was running, which must not happen. */
static bool
lco_mask_spill_resolve_positions(struct lco_program *program,
                                 struct lco_mask_spill_live *live)
{
   for (size_t d = 0; d < live->def_count; ++d) {
      struct lco_mask_spill_def_site *site = &live->def_sites[d];
      if (site->block >= program->block_count)
         return false;
      struct lco_block *block = program->blocks[site->block];
      size_t index = SIZE_MAX;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         if (block->instructions[i] == site->instruction) {
            index = i;
            break;
         }
      }
      if (index == SIZE_MAX)
         return false;
      site->instr = index;
   }
   for (size_t u = 0; u < live->use_count; ++u) {
      struct lco_mask_spill_use *use = &live->uses[u];
      if (use->block >= program->block_count)
         return false;
      struct lco_block *block = program->blocks[use->block];
      size_t index = SIZE_MAX;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         if (block->instructions[i] == use->instruction) {
            index = i;
            break;
         }
      }
      if (index == SIZE_MAX)
         return false;
      use->instr = index;
   }
   return true;
}


static bool
lco_spill_one_lane_mask(struct lco_program *program,
                        struct lco_mask_spill_live *live,
                        struct lco_lane_spill_slot *slots,
                        size_t *slot_count, size_t slot_capacity,
                        bool *needs_slot, uint32_t *spill_temp_out, char *error,
                        size_t error_size)
{
   *needs_slot = false;
   *spill_temp_out = UINT32_MAX;
   if (!live->use_count)
      return true;
   if (!lco_mask_spill_resolve_positions(program, live))
      goto invalid;

   /* Spill the mask value to an ordinary scalar register and reload it with
    * plain scalar moves.  Lane-mask values are ordinary SGPR words in the
    * selector model, so this round trip is independent of the executing lane
    * mask.  A VGPR round trip that rebuilt the mask with v_select/v_cmp does
    * not work: the hardware evaluates compares under the lane mask the
    * instruction selects, so reloading a mask in a region that no longer
    * covered the mask's lanes returns an empty mask and whole divergent arms
    * are skipped. */
   /* Global span of this mask: block bases plus the block-local indices.
    * Every definition site counts, not just the first: the save is inserted
    * after each of them, so a later definition writes the shared slot too and a
    * slot reused before that write would hand the earlier reload the wrong
    * value. */
   size_t base = 0, start = SIZE_MAX, end = 0;
   size_t start_block = 0, end_block = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const size_t count = program->blocks[b]->instruction_count;
      for (size_t d = 0; d < live->def_count; ++d) {
         if (live->def_sites[d].block != b)
            continue;
         const size_t pos = base + live->def_sites[d].instr;
         if (pos < start) {
            start = pos;
            start_block = b;
         }
         if (pos > end) {
            end = pos;
            end_block = b;
         }
      }
      for (size_t u = 0; u < live->use_count; ++u) {
         if (live->uses[u].block == b &&
             base + live->uses[u].instr > end) {
            end = base + live->uses[u].instr;
            end_block = b;
         }
      }
      base += count;
   }
   if (start == SIZE_MAX)
      start = 0;

   struct lco_index spill;
   bool reused = false;
   /* Debug probe: keep the saved mask in lane-mask register p1 instead of a
    * scalar slot, so a shader whose result depends on the saved mask shows
    * whether p1 survives a divergent region.  The spill slot model assumes one
    * slot per spilled mask and this arm always uses the same register. */
   const bool probe_p1 = lco_flag_enabled(LCO_FLAG_MASK_SAVE_P1);
   if (lco_debug_enabled(LCO_DEBUG_SPILL))
      fprintf(stderr, "lco:   spill t%u span [%zu,%zu] slots=%zu\n",
              live->temp, start, end, *slot_count);
   for (size_t i = 0; i < *slot_count; ++i) {
      if (slots[i].start == SIZE_MAX)
         continue;
      /* Layout-order disjointness alone is not enough: see
       * lco_spill_interval_has_back_edge. */
      const bool ranges_disjoint = end < slots[i].start || start > slots[i].end;
      const size_t lo_block = slots[i].start_block < start_block
                                 ? slots[i].start_block
                                 : start_block;
      const size_t hi_block = slots[i].end_block > end_block
                                 ? slots[i].end_block
                                 : end_block;
      bool slot_free =
         ranges_disjoint &&
         !lco_spill_interval_has_back_edge(program, lo_block, hi_block);
      /* A path may leave both intervals and return to the earlier reader.
       * The intervals may arrive in either order in the spill batch. */
      if (slot_free && start_block != slots[i].start_block) {
         const bool new_is_later = start > slots[i].end;
         const size_t later = new_is_later ? start_block : slots[i].start_block;
         const size_t earlier = new_is_later ? slots[i].start_block : start_block;
         const size_t earlier_end = new_is_later ? slots[i].end_block : end_block;
         slot_free = !lco_spill_block_reaches_range(program, later, earlier, earlier_end);
      }
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr, "lco:     slot t%u [%zu,%zu] %s\n",
                 slots[i].temp, slots[i].start, slots[i].end,
                 slot_free ? "FREE" : "BUSY");
      if (slot_free) {
         /* In p1 mode a disjoint saved mask can reuse the same register; the
          * slot record only keeps the interval bookkeeping. */
         spill = probe_p1
                    ? lco_fixed(LCO_REG_LANE_MASK, 0x7d)
                    : (struct lco_index){ .kind = LCO_INDEX_TEMP,
                                          .reg_class = LCO_REG_SGPR,
                                          .value = slots[i].temp };
         reused = true;
         break;
      }
   }
   if (probe_p1 && !reused) {
      /* One register cannot hold two simultaneously live saved masks.  Refuse
       * instead of letting the second save overwrite the first: the probe
       * would otherwise report "p1 is not ordinary storage" for a shader that
       * merely needs two slots. */
      if (*slot_count) {
         if (error && error_size)
            snprintf(error, error_size, "LCO_MASK_SAVE_P1 needs another saved mask");
         program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
         return false;
      }
      slots[*slot_count] = (struct lco_lane_spill_slot){
         .temp = UINT32_MAX,
         .start = start,
         .end = end,
         .start_block = start_block,
         .end_block = end_block,
      };
      ++*slot_count;
      spill = lco_fixed(LCO_REG_LANE_MASK, 0x7d);
   } else if (!reused) {
      if (*slot_count == slot_capacity) {
         *needs_slot = true;
         return false;
      }
      /* The slot is an ordinary scalar, and that is deliberate: it is the
       * "parked" home of a mask, so it must not itself look like a mask value
       * to the spill that owns this pass - the pass would try to park its own
       * slots and walk into its slot budget (measured: making this
       * LCO_REG_LANE_MASK turned mask_depth100/200 into 'lane mask spill slot
       * budget').
       *
       * What that costs is class coverage: a mask parked here is an ordinary
       * scalar afterwards, so the class-based LDS spill (lco_ir_spill_lane_masks
       * takes LCO_REG_LANE_MASK only) cannot reach it.  With 200 nested regions
       * ninety of these slots stay live to the innermost store and fill the
       * whole scalar file (measured with LCO_RA_FAIL_LIVE=1: 90 of the 92 live
       * scalars are p_copy of a lane-mask source).  That is why a compute stage
       * with an LDS carrier does not use this pass at all - see
       * lco_pass_lane_spill. */
      spill = lco_temp(program, LCO_REG_SGPR);
      slots[*slot_count] = (struct lco_lane_spill_slot){
         .temp = spill.value,
         .start = start,
         .end = end,
         .start_block = start_block,
         .end_block = end_block,
      };
      (*slot_count)++;
   }
   *spill_temp_out = spill.value;
   for (size_t site_index = 0; site_index < live->def_count;
        ++site_index) {
      struct lco_mask_spill_def_site *site =
         &live->def_sites[site_index];
      struct lco_block *def_block = program->blocks[site->block];
      size_t def_instr = SIZE_MAX;
      for (size_t i = 0; i < def_block->instruction_count; ++i) {
         if (def_block->instructions[i] == site->instruction) {
            def_instr = i;
            break;
         }
      }
      if (def_instr == SIZE_MAX)
         goto invalid;
      const struct lco_index old_def = site->instruction->defs[site->slot];
      if (old_def.kind != LCO_INDEX_TEMP || old_def.value != live->temp ||
          old_def.reg_class != LCO_REG_LANE_MASK)
         goto invalid;
      /* A spilled value can have definitions on several predecessor paths
       * (and can be redefined by a loop-carried parallel copy).  Keeping the
       * original SSA temporary as the source of every save makes the linear
       * allocator hold one physical lane-mask register until the last save,
       * even though all real consumers are reloaded from the scalar slot.
       * Give each definition its own short-lived carrier; the save immediately
       * following it is then the carrier's only use.  The original value has
       * no remaining consumers because the reload loop below rewrites them. */
      const struct lco_index save_source =
         lco_temp(program, LCO_REG_LANE_MASK);
      site->instruction->defs[site->slot] = save_source;
      /* A p_copy (not a raw s_mov): the spill SGPR is defined once per
       * predecessor block, and only p_copy definitions get the RA's
       * later-predecessor register-reuse rule.  lco_lower_program emits
       * the actual scalar move. */
      struct lco_instr *save = lco_instr_create(LCO_OPCODE_P_COPY);
      if (!save ||
          !lco_instr_set_def(save, 0, spill) ||
          !lco_instr_set_src(save, 0, save_source)) {
         free(save);
         goto oom;
      }
      if (!lco_block_insert_at(def_block, def_instr + 1, save)) {
         free(save);
         goto oom;
      }
      for (size_t u = 0; u < live->use_count; ++u) {
         if (live->uses[u].block == site->block &&
             live->uses[u].instr > def_instr)
            ++live->uses[u].instr;
      }
      for (size_t t = site_index + 1; t < live->def_count; ++t) {
         if (live->def_sites[t].block == site->block &&
             live->def_sites[t].instr > def_instr)
            ++live->def_sites[t].instr;
      }
   }

   /* Reload the mask before every use with a fresh temporary. */
   for (size_t u = 0; u < live->use_count; ++u) {
      struct lco_mask_spill_use *use = &live->uses[u];
      struct lco_block *block = program->blocks[use->block];
      struct lco_instr *use_instr = block->instructions[use->instr];
      const struct lco_index fresh = lco_temp(program, LCO_REG_LANE_MASK);
      struct lco_instr *reload = lco_instr_create(LCO_OPCODE_S_MOV_B32);
      if (!reload ||
          !lco_instr_set_def(reload, 0, fresh) ||
          !lco_instr_set_src(reload, 0, spill)) {
         free(reload);
         goto oom;
      }
      if (!lco_block_insert_at(block, use->instr, reload)) {
         free(reload);
         goto oom;
      }
      for (size_t u2 = u + 1; u2 < live->use_count; ++u2) {
         if (live->uses[u2].block == use->block &&
             live->uses[u2].instr >= use->instr)
            ++live->uses[u2].instr;
      }
      /* One reload supplies every occurrence of the word in this instruction,
       * including PJ2. Keep each operand's logical view and modifiers. */
      do {
         struct lco_index *op = use->src == use_instr->num_srcs
                                ? &use_instr->gate : &use_instr->srcs[use->src];
         op->value = fresh.value;
         if (u + 1 == live->use_count || live->uses[u + 1].instruction != use_instr)
            break;
         use = &live->uses[++u];
      } while (true);
   }
   return true;

oom:
   if (error && error_size)
      snprintf(error, error_size, "out of memory spilling a lane mask");
   program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return false;
invalid:
   if (error && error_size)
      snprintf(error, error_size, "invalid lane mask spill use");
   program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return false;
}

bool
lco_spill_lane_masks(struct lco_program *program, char *error,
                     size_t error_size)
{
   if (lco_debug_enabled(LCO_DEBUG_SPILL))
      fprintf(stderr, "lco: lane mask spill entry stage=%d temps=%u\n",
              (int)program->stage, program->next_temp);
   uint32_t *spill_temps = NULL;
   size_t spill_temp_count = 0;
   size_t spill_temp_capacity = 0;
   const char *budget_env = lco_flag_value(LCO_FLAG_LANE_SPILL_SAVES);
   unsigned spill_budget = budget_env ? (unsigned)strtoul(budget_env, NULL, 10)
                                      : 1024;
   const unsigned spill_budget_limit = spill_budget;
   struct lco_lane_spill_slots spill_slots = {0};
   spill_slots.slots = spill_slots.inline_slots;
   spill_slots.capacity = ARRAY_SIZE(spill_slots.inline_slots);
   if (lco_debug_enabled(LCO_DEBUG_SPILL_IR))
      lco_print_program(program, stderr);
   /* Read the two switches once: the clobber predicate would otherwise call
    * lco_flag_value() for every memory instruction on every pass. */
   const bool mask_hazard_samples =
      lco_flag_value(LCO_FLAG_MASK_HAZARD_SAMPLES) != NULL;
   const bool mask_hazard_flat =
      lco_flag_value(LCO_FLAG_MASK_HAZARD_FLAT) != NULL;
   for (unsigned pass = 0;; ++pass) {
      bool progressed = false;
      if (pass > (1u << 16)) {
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size, "lane mask spill made no progress");
         return false;
      }
      struct lco_mask_spill_live *lives = NULL;
      size_t live_count = 0;
      if (!lco_mask_spill_collect(program, &lives, &live_count,
                                  spill_temps, spill_temp_count)) {
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory collecting lane mask liveness");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr, "lco: lane mask collect: live=%zu pass=%u\n",
                 live_count, pass);
      if (!live_count) {
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         return true;
      }
      /* LG200 hardware clears the lane masks when a vector memory instruction
       * executes between the definition and a use: an interleaved attribute
       * load between a compare and its AND leaves the AND reading a cleared
       * mask.  Spill any mask whose live range crosses such an instruction
       * (save to a VGPR right after the definition and reload before every
       * use).
       *
       * LOONG_MASK_SPILL_OFF=1 disables the cross-block half of the rule
       * (diagnostic only: it isolates the spill round trip). */
      /* Every mask whose live range crosses a clobbering instruction, gathered
       * in this one analysis pass instead of one per pass.  The set is stable:
       * a spill inserts only a p_copy right after a definition and s_mov_b32
       * reloads immediately before uses, and neither opcode is in the
       * lane-mask clobber class, so no rewrite creates a hazard for another
       * mask.  Deciding for all of them here is therefore equivalent to
       * spilling them one per pass - it just skips the N-1 full
       * collect/peak/hazard re-analyses.  This follows ACO, which makes every
       * spill decision in a single spill_ctx traversal (aco_spill.cpp
       * spill()/spill_block()) rather than restarting liveness per value. */
      struct lco_mask_spill_live **hazards =
         live_count ? malloc(live_count * sizeof(*hazards)) : NULL;
      size_t hazard_count = 0;
      const char *hazard_op_name = "?";
      /* Diagnostic: masks whose hazard is already neutralised by a save. */
      const char *save_op_name = "?";
      bool covered = false;
      const bool crossblock_spill = lco_flag_value(LCO_FLAG_MASK_SPILL_OFF) == NULL;
      /* Diagnostic: turns the whole clobber rule off.  A comparison result has
       * been seen surviving a texture fetch between the comparison and its use,
       * so the rule can be checked against real samples. */
      const bool hazard_rule = lco_flag_value(LCO_FLAG_NO_MASK_HAZARD) == NULL;
      if (live_count && !hazards) {
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory collecting lane mask hazards");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      /* The reader index is built once per analysis round: every hazardous
       * mask below is queried, but the program stays stable until the spill
       * instructions are inserted. */
      struct lco_lane_reader_index readers = {0};
      if (hazard_rule && !lco_lane_reader_index_build(program, &readers)) {
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         free(hazards);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory indexing lane mask readers");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      struct lco_clobber_index clobbers = {0};
      if (hazard_rule &&
          !lco_clobber_index_build(program, mask_hazard_samples,
                                   mask_hazard_flat, &clobbers)) {
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_reader_index_finish(&readers);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         free(hazards);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory indexing lane mask clobbers");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      for (size_t k = 0; k < live_count; ++k) {
         /* Audit aid for the clobber set (LOONG_DUMP_HAZARD_SCAN=1): a mask
          * is skipped here - before the scan ever looks at the instructions
          * between its definition and its use - when it has no use or is
          * already a reload of a spilled mask, so a memory instruction that
          * is in the clobber set can still have no effect on a shader. */
         if (lco_debug_enabled(LCO_DEBUG_HAZARD_SCAN))
            fprintf(stderr, "lco: hazard scan t%u uses=%zu reload=%d\n",
                    lives[k].temp, (size_t)lives[k].use_count,
                    (int)lco_mask_spill_is_reload(&lives[k], spill_temps,
                                                  spill_temp_count));
         if (!lives[k].use_count ||
             lco_mask_spill_is_reload(&lives[k], spill_temps,
                                      spill_temp_count))
            continue;
         const struct lco_mask_spill_use *last =
            &lives[k].uses[lives[k].use_count - 1];
         if (!hazard_rule)
            continue;
         /* Position of the first save this pass inserted for this mask, if
          * any.  Everything the mask carries is already in that scalar by
          * then, so a clobbering instruction *after* the save cannot harm
          * any use, and re-spilling the mask would add a save per round
          * without ever removing the reported hazard. */
         size_t save_block = 0, save_instr = 0;
         const bool has_save = lco_mask_spill_first_save(
            program, &readers, &lives[k], spill_temps, spill_temp_count,
            &save_block, &save_instr);
         if (last->block != lives[k].def_block) {
            if (!crossblock_spill)
               continue;
            /* Only a clobbering instruction *between* the definition and the
             * use forces a spill.  Treating every cross-block range as
             * hazardous spills hundreds of masks per shader and makes the
             * driver spend the whole run compiling. */
            /* Only the instructions actually between the definition and the
             * use can clobber the value: the tail of the definition block,
             * the head of the use block, and the blocks a forward path runs
             * through.  Scanning whole blocks (or the whole range) flagged
             * every mask that spans a loop, which then needs hundreds of spills
             * and breaks VGPR encoding ('v_mul_f32 requires an 8-bit VGPR
             * destination'). */
            const size_t db = lives[k].def_block;
            const size_t ub = last->block;
            /* Def tail, then use head, then the forward blocks between;
             * a back edge has no blocks between. */
            int32_t clob = lco_clobber_index_first(
               &clobbers, clobbers.base[db] + lives[k].def_instr + 1,
               clobbers.base[db + 1]);
            if (clob < 0)
               clob = lco_clobber_index_first(&clobbers, clobbers.base[ub],
                                              clobbers.base[ub] + last->instr);
            if (clob < 0 && db < ub)
               clob = lco_clobber_index_first(&clobbers, clobbers.base[db + 1],
                                              clobbers.base[ub]);
            if (clob < 0)
               continue;
            const char *hazard_op =
               lco_clobber_index_name(program, &clobbers, (size_t)clob);
            if (has_save && (save_block < lives[k].def_block ||
                             save_block > last->block ||
                             save_block == lives[k].def_block)) {
               covered = true;
               /* Report the clobber this range actually crosses; the outer
                * hazard_op_name still holds a previous mask's opcode. */
               save_op_name = hazard_op;
               continue;
            }
            hazard_op_name = hazard_op;
            hazards[hazard_count++] = &lives[k];
            continue;
         }
         const size_t db = lives[k].def_block;
         const int32_t clob = lco_clobber_index_first(
            &clobbers, clobbers.base[db] + lives[k].def_instr + 1,
            clobbers.base[db] + last->instr);
         if (clob >= 0) {
            const size_t i = (size_t)clob - clobbers.base[db];
            if (has_save && save_block == lives[k].def_block &&
                save_instr < i) {
               /* Saved (to a scalar this register is copied out to) before
                * the clobbering instruction: the reload before the use reads
                * the save, so the register value no longer matters. */
               covered = true;
               save_op_name =
                  lco_clobber_index_name(program, &clobbers, (size_t)clob);
            } else {
               hazard_op_name =
                  lco_clobber_index_name(program, &clobbers, (size_t)clob);
               hazards[hazard_count++] = &lives[k];
            }
         }
      }
      lco_clobber_index_finish(&clobbers);
      lco_lane_reader_index_finish(&readers);
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr, "lco: mask clobber scan: %zu live, %zu hazards (%s), covered=%d (%s)\n",
                 live_count, hazard_count, hazard_op_name, (int)covered, save_op_name);
      if (!hazard_count) {
         free(hazards);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         return true;
      }
      if (lco_flag_enabled(LCO_FLAG_MASK_SAVE_P1) && hazard_count > 1) {
         free(hazards);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
         if (error && error_size)
            snprintf(error, error_size,
                     "LCO_MASK_SAVE_P1 needs a single saved mask (batch %zu)",
                     hazard_count);
         return false;
      }
      for (size_t c = 0; c < hazard_count; ++c) {
         struct lco_mask_spill_live *target = hazards[c];
         if (!lco_lane_spill_slots_refresh(program, &spill_slots)) {
            free(hazards);
            lco_mask_spill_lives_free(lives, live_count);
            lco_lane_spill_slots_finish(&spill_slots);
            free(spill_temps);
            if (error && error_size)
               snprintf(error, error_size,
                        "out of memory refreshing lane mask spill slots");
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            return false;
         }
         uint32_t spilled = UINT32_MAX;
         bool needs_slot = false;
         bool spill_succeeded = lco_spill_one_lane_mask(
            program, target, spill_slots.slots, &spill_slots.count,
            spill_slots.capacity, &needs_slot, &spilled, error, error_size);
         while (!spill_succeeded && needs_slot) {
            bool out_of_memory = false;
            if (!lco_lane_spill_slots_grow(&spill_slots, spill_budget_limit,
                                           &out_of_memory)) {
               if (error && error_size)
                  snprintf(error, error_size, "%s",
                           out_of_memory
                              ? "out of memory growing lane mask spill slots"
                              : "lane mask spill slot budget");
               program->failure = out_of_memory ? LCO_FAILURE_OUT_OF_MEMORY
                                                : LCO_FAILURE_LANE_MASK_EXHAUSTED;
               break;
            }
            spill_succeeded = lco_spill_one_lane_mask(
               program, target, spill_slots.slots, &spill_slots.count,
               spill_slots.capacity, &needs_slot, &spilled, error, error_size);
         }
         if (!spill_succeeded) {
            free(hazards);
            lco_mask_spill_lives_free(lives, live_count);
            lco_lane_spill_slots_finish(&spill_slots);
            free(spill_temps);
            return false;
         }
         if (lco_debug_enabled(LCO_DEBUG_SPILL))
            fprintf(stderr,
                    "lco:   spilled mask t%u -> sgpr t%u (uses %zu, defs %zu,"
                    " def block %zu, def opcode %s)\n",
                    target->temp, spilled, target->use_count,
                    target->def_count, target->def_block,
                    target->def_count && target->def_sites[0].instruction
                       ? lco_opcode_infos[target->def_sites[0].instruction->opcode].name
                       : "?");
         if (spilled != UINT32_MAX) {
            if (!spill_budget) {
               free(hazards);
               lco_mask_spill_lives_free(lives, live_count);
               lco_lane_spill_slots_finish(&spill_slots);
               free(spill_temps);
               if (lco_debug_enabled(LCO_DEBUG_SPILL_FAIL))
                  lco_print_program(program, stderr);
               if (error && error_size)
                  snprintf(error, error_size,
                           "lane mask spill needs more than %u saves",
                           spill_budget_limit);
               program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
               return false;
            }
            spill_budget--;
            progressed = true;
            /* The probe writes physical p1. Its selector is not an SSA temp. */
            if (lco_flag_enabled(LCO_FLAG_MASK_SAVE_P1))
               continue;
            if (spill_temp_count == spill_temp_capacity) {
               const size_t nc =
                  spill_temp_capacity ? spill_temp_capacity * 2 : 16;
               uint32_t *nt = realloc(spill_temps, nc * sizeof(*nt));
               if (!nt) {
                  free(hazards);
                  lco_mask_spill_lives_free(lives, live_count);
                  lco_lane_spill_slots_finish(&spill_slots);
                  free(spill_temps);
                  if (error && error_size)
                     snprintf(error, error_size,
                              "out of memory spilling a lane mask");
                  program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  return false;
               }
               spill_temps = nt;
               spill_temp_capacity = nc;
            }
            spill_temps[spill_temp_count++] = spilled;
         }
      }
      free(hazards);
      lco_mask_spill_lives_free(lives, live_count);
      if (!progressed) {
         /* Nothing left to spill: the remaining complaint cannot be fixed by
          * this pass, so stop rather than spin. */
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size, "lane mask spill made no progress");
         return false;
      }
   }
}
