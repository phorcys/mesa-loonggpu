/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_abi.h"
#include "lco_builder.h"
#include "lco_cfg.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_ra_internal.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"


/* Defined below; the reload rewrite and the entry insertion both use them. */
static struct lco_instr *
lco_ir_spill_detach_terminator(struct lco_block *block);
static bool
lco_ir_spill_emit_address_from_lane(struct lco_builder *builder,
                                    struct lco_index addr,
                                    struct lco_index lane_word,
                                    unsigned base, const unsigned local[3],
                                    unsigned slot);

/* Where a spilled value lives.
 *
 * Compute parks values in LDS: the region is sized by the workgroup and each
 * invocation picks its own word with the flattened local invocation id.  A
 * vertex stage has no workgroup, so its slots live in a driver-allocated
 * scratch buffer reached through a packed buffer descriptor (lco_abi.h
 * LCO_ABI_VS_SCRATCH_*): the per-invocation block holds the slots and the
 * descriptor names the buffer.  Everything above the address emission - victim
 * selection, dominance checks, reload rewriting - is the same for both. */
struct lco_spill_place {
   bool buffer;
   /* LDS: byte offset of the slot table.  Buffer: byte offset of the first slot
    * inside one invocation's scratch block. */
   unsigned base;
   const unsigned *local; /* LDS only: the workgroup's three dimensions */
   /* Buffer only: bytes one invocation addresses, i.e. the stride between
    * invocations, which is also what the driver allocates per invocation. */
   unsigned scratch_size;
   /* Buffer only: first word of the four-SGPR packed descriptor, and the
    * per-instance byte stride the driver staged for this draw. */
   struct lco_index descriptor;
   struct lco_index stride;
   /* LDS only: the invocation's byte offset inside a slot word, computed once
    * at the entry (see lco_ir_spill_insert_lane_word). */
   struct lco_index lane_word;
   bool lane_word_valid;
};

/* Byte offset of spill slot `slot` inside one invocation's scratch block:
 *
 *   vertex_id * scratch_size + instance_id * instance_stride + slot * 4
 *
 * The per-instance stride is a value only the driver knows (the draw's vertex
 * count times the per-invocation size), so it is staged and copied from the
 * scalar file into a short-lived VGPR here instead of being kept live across
 * the shader. */
static bool
lco_ir_spill_emit_scratch_address(struct lco_builder *builder,
                                  struct lco_index addr,
                                  const struct lco_spill_place *place,
                                  unsigned slot)
{
   const uint64_t offset = (uint64_t)place->base + (uint64_t)slot * 4u;
   if (place->scratch_size == 0 || offset > UINT32_MAX)
      return false;
   const struct lco_index stride = lco_temp(builder->program, LCO_REG_VGPR);
   return lco_build_v_mov_b32(builder, stride, place->stride) &&
          lco_build_v_mul_imm_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 0),
                                  lco_constant(place->scratch_size)) &&
          lco_build_v_mad_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 1), stride,
                              addr) &&
          lco_build_v_add_imm_u32(builder, addr, addr,
                                  lco_constant((uint32_t)offset));
}


/* IR scratch spill LDS layout: the spill region holds one slot per
 * live value per invocation, so it costs local_size * slots * 4 bytes appended
 * after the shader's own shared allocation.  The driver refuses a pipeline
 * whose shared_size exceeds LOONGVK_MAX_COMPUTE_SHARED_MEMORY (16 KiB,
 * loongvk_cs_limits.h) and reports it as a pipeline-creation failure far from
 * the shader that caused it, so the compiler has to fail closed here instead:
 * a spill that does not fit is a refusal with a reason, never a shader the
 * driver silently rejects later.
 *
 * base is the offset the slots start at, aligned to 16 bytes like shared
 * allocations themselves; bytes is the reservation size.  Returns false when
 * the request is meaningless (no slots, no local size) or does not fit.
 *
 * This is why the spill is a compute-stage rescue and nothing else: the region
 * is addressed by the flattened invocation id, and a vertex or fragment shader
 * has no workgroup to size it by (local_size is 0).  Extending the rescue to
 * the graphics stages needs a scratch buffer instead of LDS, which is a
 * different mechanism, not a knob. */
bool
lco_ir_spill_lds_layout(unsigned shared_bytes, unsigned slots,
                        unsigned local_size, unsigned *base, unsigned *bytes)
{
   /* Mirrors LOONGVK_MAX_COMPUTE_SHARED_MEMORY; the compiler cannot include
    * the Vulkan header, so the value is duplicated with this pointer. */
   const unsigned limit = 16384;
   if (slots == 0 || local_size == 0 || local_size > 1024)
      return false;
   const uint64_t need = (uint64_t)slots * local_size * 4u;
   if (need == 0)
      return false;
   const uint64_t aligned = ((uint64_t)shared_bytes + 15u) & ~(uint64_t)15u;
   if (aligned + need > limit)
      return false;
   if (base)
      *base = (unsigned)aligned;
   if (bytes)
      *bytes = (unsigned)need;
   return true;
}

/* Apply the spill decision.  Multi-block insertion needs dominator-aware
 * placement, so a shape this pass cannot lay out returns without touching the
 * program and a caller can run it unconditionally. */
/* Upper bound on the slots one call may park.  The capacity derived from the
 * workgroup size can reach thousands for a one-lane wave, and a loop that large
 * spends minutes when the peak moves slowly. */
#define LCO_IR_SPILL_MAX_SLOTS 256u

/* A group is read or written as one contiguous window, so parking a single
 * member in LDS breaks it: a buffer descriptor is a four-word tuple the
 * load copies as a unit, and a group definition writes several bits of state at
 * once.  Mark every temporary that takes part in a group - the definitions of a
 * group-writing instruction, the sources of an explicit source group, and the
 * base plus the implicit tail words of a buffer or texture descriptor. */
static bool *
lco_ir_spill_grouped_temps(const struct lco_program *program)
{
   const uint32_t ntemps = program->next_temp ? program->next_temp : 1;
   bool *grouped = calloc(ntemps, sizeof(*grouped));
   if (!grouped)
      return NULL;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->def_group_size > 1) {
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind == LCO_INDEX_TEMP && def.value < ntemps)
                  grouped[def.value] = true;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP)
               continue;
            unsigned width = lco_descriptor_width(instr, s);
            if (info->src_group_size > 1 && s < info->src_group_size &&
                width < info->src_group_size)
               width = info->src_group_size;
            for (unsigned k = 0; k < width && k < 8; ++k) {
               const uint32_t member = src.value + k;
               if (member < ntemps)
                  grouped[member] = true;
            }
         }
      }
   }
   return grouped;
}

/* Rewrite every read of \p victim in \p block to read a fresh reload,
 * inserting address + load + wait before each read.  The block's terminator
 * must already be detached: the sequence is appended at the end and then moved
 * into place, and the builder refuses to append behind a terminator.  Each read
 * gets its own reload and address temporary: a single reload for all uses keeps
 * the range as long as the victim's own whenever the reads sit far apart, and
 * one shared address temporary stays live from its first use to its last and
 * cancels the register the spill just freed.  The wait is emitted here because
 * this pass runs after the wait pass, so the hazard checker would otherwise
 * reject the shader ("v_add_f32 reads t300 before its wait"). */
static bool
lco_ir_spill_reload_uses(struct lco_program *program, struct lco_block *block,
                         uint32_t victim_value, size_t from,
                         const struct lco_spill_place *place, unsigned slot,
                         unsigned *reloads)
{
   struct lco_builder builder = lco_builder_init(program, block);
   size_t scan = from;
   while (scan < block->instruction_count) {
      const struct lco_instr *instr = block->instructions[scan];
      unsigned hit = UINT32_MAX;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
             instr->srcs[s].value == victim_value) {
            hit = s;
            break;
         }
      if (hit == UINT32_MAX) {
         ++scan;
         continue;
      }
      const struct lco_index reload = lco_temp(program, LCO_REG_VGPR);
      const struct lco_index addr = lco_temp(program, LCO_REG_VGPR);
      const size_t at = block->instruction_count;
      if (place->buffer) {
         /* The drain belongs between the address and the load, not before the
          * sequence: every reload carries its own address computation, so a
          * check placed before the sequence ends up separated from the load by
          * three instructions and the hazard rule (any vector store pending
          * fails a vector load) still fires. */
         if (!lco_ir_spill_emit_scratch_address(&builder, addr, place, slot))
            return false;
         struct lco_instr *drain = lco_instr_create(LCO_OPCODE_CHECK);
         if (!drain || !lco_block_add_instr(block, drain))
            return false;
         drain->is_spill_wait = true;
         if (!lco_build_load_v_buff_b32(&builder, reload, addr,
                                        place->descriptor, lco_constant(0)))
            return false;
      } else if (!(place->lane_word_valid
                      ? lco_ir_spill_emit_address_from_lane(
                           &builder, addr, place->lane_word, place->base,
                           place->local, slot)
                      : lco_ir_spill_emit_address(&builder, addr, place->base,
                                                 place->local, slot)) ||
                 !lco_build_load_sm_b32(&builder, reload, addr)) {
         return false;
      }
      block->instructions[block->instruction_count - 1]->is_spill_access = true;
      struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
      if (!wait || !lco_block_add_instr(block, wait)) {
         free(wait);
         return false;
      }
      wait->is_spill_wait = true;
      /* Move the whole sequence forward in order.  Taking the last instruction
       * repeatedly and inserting each at the same position reverses it, which
       * puts the check before the load - exactly the hazard it prevents. */
      const size_t count = block->instruction_count - at;
      struct lco_instr *seq[8];
      if (count > ARRAY_SIZE(seq))
         return false;
      for (size_t k = 0; k < count; ++k)
         seq[k] = block->instructions[at + k];
      block->instruction_count = at;
      for (size_t k = 0; k < count; ++k)
         if (!lco_block_insert_instr_at(block, scan + k, seq[k]))
            return false;
      /* The instruction moved down; keep the operand's modifier and
       * uniformity bits, exactly like the allocator does. */
      struct lco_instr *use = block->instructions[scan + count];
      const uint8_t modifiers = use->srcs[hit].modifiers;
      const uint8_t uniformity = use->srcs[hit].uniformity;
      /* Invariant: the sequence ends with its wait and the next instruction is
       * the use being rewritten.  When this fires the printed indices say who
       * moved what. */
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS) &&
          (block->instructions[scan + count - 1]->opcode != LCO_OPCODE_CHECK ||
           block->instructions[scan + count] != use))
         fprintf(stderr,
                 "  ORDER-VIOLATION scan=%zu count=%zu last=%s use=%s at=%s%c",
                 scan, count,
                 lco_opcode_infos[block->instructions[scan + count - 1]->opcode]
                    .name,
                 lco_opcode_infos[use->opcode].name,
                 lco_opcode_infos[block->instructions[scan + count]->opcode].name,
                 10);
      use->srcs[hit] = reload;
      use->srcs[hit].modifiers = modifiers;
      use->srcs[hit].uniformity = uniformity;
      ++*reloads;
      scan += count;
   }
   return true;
}


/* Move the instructions a builder appended to the entry block behind the entry
 * mask capture, so the program's entry shape (capture first) still holds for
 * every pass that reads it.  @at is the instruction count before the append;
 * the block's terminator is detached while the sequence is moved and put back
 * afterwards. */
static bool
lco_ir_spill_dock_entry_sequence(struct lco_program *program,
                                 struct lco_instr *terminator, size_t at)
{
   struct lco_block *entry = program->blocks[0];
   size_t position = 0;
   while (position < at &&
          (entry->instructions[position]->is_entry_capture ||
           entry->instructions[position]->opcode == LCO_OPCODE_S_WQM_B32))
      ++position;
   const size_t count = entry->instruction_count - at;
   struct lco_instr *seq[8];
   if (count > ARRAY_SIZE(seq)) {
      if (terminator)
         (void)lco_block_add_instr(entry, terminator);
      return false;
   }
   for (size_t k = 0; k < count; ++k)
      seq[k] = entry->instructions[at + k];
   entry->instruction_count = at;
   bool ok = true;
   for (size_t k = 0; k < count && ok; ++k)
      ok = lco_block_insert_instr_at(entry, position + k, seq[k]);
   if (ok && terminator)
      ok = lco_block_add_instr(entry, terminator);
   return ok;
}

/* The invocation's byte offset inside one slot word, computed once at the
 * entry:
 *
 *   lane_word = (v0 + local_x * (v1 + local_y * v2)) << 2
 *
 * Every store and reload then needs a single immediate add instead of
 * rebuilding the whole chain, which a spilling shader pays per site.  Only the
 * LDS carrier uses it: the scratch carrier's address scales the
 * vertex id by the compiled stride and is short enough to leave alone. */
static bool
lco_ir_spill_insert_lane_word(struct lco_program *program,
                              struct lco_index *lane_word, char *error,
                              size_t error_size)
{
   struct lco_block *entry = program->blocks[0];
   struct lco_instr *terminator = lco_ir_spill_detach_terminator(entry);
   const size_t at = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   *lane_word = lco_temp(program, LCO_REG_VGPR);
   const unsigned local_x = program->local_size[0] ? program->local_size[0] : 1u;
   const unsigned local_y = program->local_size[1] ? program->local_size[1] : 1u;
   const unsigned local_z = program->local_size[2] ? program->local_size[2] : 1u;
   bool built =
      lco_build_v_mov_b32(&builder, *lane_word, lco_fixed(LCO_REG_VGPR, 0));
   if (built && (local_y > 1 || local_z > 1))
      built = lco_build_v_mad_u32(&builder, *lane_word,
                                  lco_fixed(LCO_REG_VGPR, 1),
                                  lco_constant(local_x), *lane_word);
   if (built && local_z > 1)
      built = lco_build_v_mad_u32(&builder, *lane_word,
                                  lco_fixed(LCO_REG_VGPR, 2),
                                  lco_constant(local_x * local_y), *lane_word);
   built = built &&
           lco_build_v_sll_b32(&builder, *lane_word, *lane_word,
                               lco_constant(2));
   if (!built ||
       !lco_ir_spill_dock_entry_sequence(program, terminator, at)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   return true;
}

/* Address of spill slot @slot from the precomputed lane word: one immediate
 * add.  Returns false when the offset no longer fits the immediate field. */
static bool
lco_ir_spill_emit_address_from_lane(struct lco_builder *builder,
                                    struct lco_index addr,
                                    struct lco_index lane_word,
                                    unsigned base, const unsigned local[3],
                                    unsigned slot)
{
   const unsigned local_x = local[0] ? local[0] : 1u;
   const unsigned local_y = local[1] ? local[1] : 1u;
   const unsigned local_z = local[2] ? local[2] : 1u;
   const uint64_t stride = (uint64_t)local_x * local_y * local_z * 4u;
   const uint64_t offset = base + (uint64_t)slot * stride;
   if (offset > 0xffffu)
      return false;
   return lco_build_v_add_imm_u32(builder, addr, lane_word,
                                  lco_constant((unsigned)offset));
}
/* Take a block's terminator out so the builder can append, and give it back
 * once the sequence has been moved into place. */
static struct lco_instr *
lco_ir_spill_detach_terminator(struct lco_block *block)
{
   if (!block->instruction_count)
      return NULL;
   struct lco_instr *last = block->instructions[block->instruction_count - 1];
   switch (last->opcode) {
   case LCO_OPCODE_EXIT:
   case LCO_OPCODE_B:
   case LCO_OPCODE_CB:
   case LCO_OPCODE_CZB:
      lco_block_remove_instr_at(block, block->instruction_count - 1);
      return last;
   default:
      return NULL;
   }
}

static bool
lco_ir_spill_block_reads(const struct lco_block *block, uint32_t temp)
{
   for (size_t i = 0; i < block->instruction_count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
             instr->srcs[s].value == temp)
            return true;
   }
   return false;
}


/* The values this pass can actually park, decided once.
 *
 * Three properties make a victim unusable: a reader its definition does not
 * dominate, no use it could reload, or a read before the definition's own wait.
 * All three hold before the first store is inserted, because this pass only
 * adds temporaries above the watermark and rewrites reads into reloads, so one
 * scan decides them here and the picker never chooses outside the set.  The
 * per-victim checks stay as a safety net, so a rejection does not rebuild
 * liveness for every retry. */
static uint8_t *
lco_ir_spill_dockable_set(const struct lco_program *program,
                          uint32_t spare_from, char *error, size_t error_size)
{
   const size_t blocks = program->block_count;
   const size_t temps = spare_from ? spare_from : 1u;
   uint8_t *dockable = calloc(temps, 1);
   uint8_t *readers = calloc(temps * (blocks ? blocks : 1u), 1);
   struct lco_live_ranges ranges = {0};
   struct lco_cfg cfg = {0};
   bool ok = dockable && readers &&
             lco_live_ranges_build(program, &ranges) &&
             lco_cfg_build(program, &cfg) && cfg.resolvable &&
             lco_cfg_compute_idom(&cfg);
   if (ok) {
      for (size_t b = 0; b < blocks; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_TEMP && src.value < spare_from)
                  readers[(size_t)src.value * blocks + b] = 1;
            }
         }
      }
   }
   for (uint32_t t = 0; ok && t < spare_from; ++t) {
      if (ranges.count[t] != 1)
         continue;
      const struct lco_live_range *range = &ranges.ranges[ranges.start[t]];
      if (range->reg_class != LCO_REG_VGPR || range->wraps)
         continue;
      const uint32_t def_block = range->def_block;
      const size_t def_at = range->def_instr;
      if (def_block >= blocks)
         continue;
      const struct lco_block *block = program->blocks[def_block];
      if (def_at >= block->instruction_count)
         continue;
      bool dominated = true;
      bool has_read = false;
      for (size_t b = 0; b < blocks && dominated; ++b) {
         if (!readers[(size_t)t * blocks + b])
            continue;
         has_read = true;
         if (b != def_block)
            dominated = lco_cfg_dominates(&cfg, def_block, b);
      }
      if (!dominated || !has_read)
         continue;
      /* A definition that is a memory read needs its wait to land before the
       * first use: the store has to go between them, and when the two bounds
       * cross there is no safe place. */
      const enum lco_wait_class def_wait =
         lco_opcode_infos[block->instructions[def_at]->opcode].wait_class;
      if (def_wait != LCO_WAIT_NONE) {
         size_t first_use = SIZE_MAX;
         for (size_t probe = def_at + 1;
              probe < block->instruction_count && first_use == SIZE_MAX;
              ++probe) {
            const struct lco_instr *candidate = block->instructions[probe];
            for (unsigned s = 0; s < candidate->num_srcs; ++s)
               if (candidate->srcs[s].kind == LCO_INDEX_TEMP &&
                   candidate->srcs[s].value == t) {
                  first_use = probe;
                  break;
               }
         }
         const size_t bound =
            first_use == SIZE_MAX ? block->instruction_count : first_use;
         bool waited = false;
         for (size_t probe = def_at + 1; probe < bound && !waited; ++probe)
            waited = block->instructions[probe]->opcode == LCO_OPCODE_CHECK;
         if (!waited)
            continue;
      }
      dockable[t] = 1;
   }
   lco_cfg_finish(&cfg);
   lco_live_ranges_finish(&ranges);
   free(readers);
   if (!ok) {
      free(dockable);
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return NULL;
   }
   return dockable;
}

/* Load the driver's scratch window once, at the entry, and hand back the
 * descriptor's first word and the staged per-instance stride.  Both come from
 * the 16-byte constant load, like every other driver-staged record, and the
 * check after them is their wait.  The sequence is moved behind the
 * entry mask capture so the program's entry shape still starts with it. */
static bool
lco_ir_spill_insert_scratch_setup(struct lco_program *program,
                                  uint32_t descriptor_offset,
                                  struct lco_spill_place *place, char *error,
                                  size_t error_size)
{
   struct lco_block *entry = program->blocks[0];
   struct lco_instr *terminator = lco_ir_spill_detach_terminator(entry);
   const size_t at = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   struct lco_index descriptor[4], staged[4];
   for (unsigned i = 0; i < 4; ++i) {
      descriptor[i] = lco_temp(program, LCO_REG_SGPR);
      staged[i] = lco_temp(program, LCO_REG_SGPR);
   }
   const struct lco_index root_lo =
      lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO);
   const struct lco_index root_hi =
      lco_fixed(LCO_REG_SGPR, LCO_ABI_CONST_ROOT_LO + 1);
   const bool built =
      lco_build_load_s_flat_w4(&builder, descriptor[0], descriptor[1],
                               descriptor[2], descriptor[3], root_lo, root_hi,
                               lco_constant(descriptor_offset)) &&
      lco_build_load_s_flat_w4(
         &builder, staged[0], staged[1], staged[2], staged[3], root_lo, root_hi,
         lco_constant(descriptor_offset + LCO_ABI_VS_SCRATCH_STRIDE_OFFSET -
                      LCO_ABI_VS_SCRATCH_DESCRIPTOR_OFFSET)) &&
      lco_build_check(&builder);
   if (!built) {
      if (terminator)
         (void)lco_block_add_instr(entry, terminator);
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   size_t position = 0;
   while (position < at &&
          (entry->instructions[position]->is_entry_capture ||
           entry->instructions[position]->opcode == LCO_OPCODE_S_WQM_B32))
      ++position;
   const size_t count = entry->instruction_count - at;
   struct lco_instr *seq[8];
   if (count > ARRAY_SIZE(seq)) {
      if (terminator)
         (void)lco_block_add_instr(entry, terminator);
      if (error && error_size)
         snprintf(error, error_size, "scratch setup does not fit");
      return false;
   }
   for (size_t k = 0; k < count; ++k)
      seq[k] = entry->instructions[at + k];
   entry->instruction_count = at;
   bool ok = true;
   for (size_t k = 0; k < count && ok; ++k)
      ok = lco_block_insert_instr_at(entry, position + k, seq[k]);
   if (ok && terminator)
      ok = lco_block_add_instr(entry, terminator);
   if (!ok) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   place->descriptor = descriptor[0];
   place->stride = staged[0];
   return true;
}

bool
lco_ir_spill_program(struct lco_program *program, unsigned reserve_vgprs,
                     unsigned local_size, uint32_t at_block, uint32_t at_instr,
                     unsigned slots_wanted, uint32_t scratch_descriptor_offset,
                     bool *changed, char *error, size_t error_size)
{
   if (changed)
      *changed = false;
   /* Read the knob here so the diagnostic below can name it. */
   unsigned forced_count = 0;
   {
      const char *force = lco_flag_value(LCO_FLAG_IR_SPILL_FORCE);
      if (force && *force)
         forced_count = (unsigned)strtoul(force, NULL, 0);
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      /* The forced count belongs on this line because it changes what the pass
       * is trying to do: LCO_IR_SPILL_FORCE=n parks n values on a program that
       * does not need it, so its limit is the program's own peak minus one
       * rather than the register file. */
      fprintf(stderr,
              "ir-spill: enter blocks=%zu local=%u reserve=%u forced=%u\n",
              program ? program->block_count : 0, local_size, reserve_vgprs,
              forced_count);
   if (!program || !program->block_count)
      return true;
   /* Where the slots can live: compute has a workgroup-sized LDS region, a
    * vertex stage has no workgroup and parks values in the driver's scratch
    * buffer (lco_abi.h LCO_ABI_VS_SCRATCH_*).  A stage with neither carrier
    * cannot be rescued and leaves the program untouched. */
   const bool scratch = program->stage == MESA_SHADER_VERTEX &&
                        scratch_descriptor_offset != 0;
   if (!scratch && program->stage != MESA_SHADER_COMPUTE)
      return true;
   /* The address needs the three local sizes, not just their product: v0/v1/v2
    * are the local invocation id per axis (lco_abi.h), so a multidimensional
    * workgroup has to be flattened.  A caller that passes a scalar (the unit
    * tests) means a 1D workgroup. */
   unsigned local[3] = {1, 1, 1};
   const bool sized =
      program->local_size[0] || program->local_size[1] || program->local_size[2];
   for (unsigned d = 0; d < 3; ++d)
      if (program->local_size[d])
         local[d] = program->local_size[d];
   if (!sized && local_size > 1)
      local[0] = local_size;
   /* An unknown workgroup size cannot be laid out.  Assuming one invocation per
    * workgroup puts every invocation of a real one into the same LDS word: the
    * local size can arrive as a specialization constant, so
    * nir->info.workgroup_size is still zero when the shader is compiled, and
    * every invocation then writes the same slot.  Refuse rather than describe a
    * launch geometry that is not the one the pipeline will use.  The scratch
    * carrier needs no geometry: the driver sizes it by the invocation count it
    * is about to launch. */
   if (!scratch && !sized && local_size == 0u) {
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr,
                 "ir-spill: skipped, the workgroup size is unknown: a spill slot"
                 " is one word per invocation%c", 10);
      return true;
   }
   const unsigned total = local[0] * local[1] * local[2];
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr,
              "ir-spill: enter blocks=%zu local=%u,%u,%u at=%u/%u slots=%u"
              " shared=%u\n",
              program->block_count, local[0], local[1], local[2], at_block,
              at_instr, slots_wanted, program->shared_size);
   /* The slot table has to live somewhere the shader's own LDS never reaches.
    * Placing it right after the declared shared size is not enough: a shader
    * with an explicitly laid-out workgroup block can write past the size it
    * reports, and a shader with no declared size still writes into the low
    * offsets.
    *
    * So when the shader addresses LDS at all, the table goes at the top of the
    * 16 KiB window instead: region = [16384 - bytes, 16384).  No
    * shader-internal offset that stays inside the window can reach it, and the
    * driver is told the full window is in use through shared_size.  A shader
    * that already needs the whole window leaves no room and is not spilled. */
   bool shader_lds = false;
   for (size_t b = 0; b < program->block_count && !shader_lds; ++b) {
      const struct lco_block *scan = program->blocks[b];
      for (size_t i = 0; i < scan->instruction_count && !shader_lds; ++i)
         shader_lds = lco_opcode_infos[scan->instructions[i]->opcode].format ==
                      LCO_FORMAT_SM_MEM;
   }
   struct lco_block *last_block = program->blocks[0];
   struct lco_ir_spill_plan_result plan = {0};
   /* The LDS layout sizes the slot table by the workgroup; the scratch carrier
    * has no window to fit and lays its slots out inside every invocation's
    * own block (plan.base is the first free byte there). */
   if (!lco_ir_spill_plan(program, reserve_vgprs, scratch ? 0u : total, &plan,
                          error, error_size))
      return false;
   /* The plan read the program's cached live ranges; everything below
    * rewrites the program, so the cache is dropped before the first edit. */
   lco_program_invalidate_live_ranges(program);
   /* LCO_IR_SPILL_FORCE=n lowers the target from the register file to the
    * program's own peak minus one, so the pass parks n values where it
    * otherwise would not run at all.  Diagnostic only: the graphics stages have
    * no LDS carrier here, so only a compute shader reacts to it. */
   const unsigned forced = forced_count;
   if (!plan.needed && !forced)
      return true;
   /* The plan only fills in the LDS layout when it decides a spill is needed.
    * Forced mode needs the layout anyway: base 0 would put the region on top of
    * the shader's own shared memory. */
   if (forced && !plan.needed) {
      const unsigned layout_slots = forced;
      if (scratch) {
         /* No window to fit: the reservation is the slot count itself, placed
          * behind whatever private size the shader already reports. */
         plan.base = (program->scratch_size + 3u) & ~3u;
         plan.bytes = layout_slots * 4u;
         plan.slots = layout_slots;
      } else {
         unsigned layout_base = 0, layout_bytes = 0;
         if (!lco_ir_spill_lds_layout(program->shared_size, layout_slots, total,
                                      &layout_base, &layout_bytes)) {
            /* The shader already uses the window: the spill is an optimization,
             * so a shader that cannot share the space does not get it. */
            if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
               fprintf(stderr,
                       "ir-spill: skipped, the shader already uses the LDS"
                       " window%c", 10);
            return true;
         }
         plan.base = layout_base;
         plan.bytes = layout_bytes;
         plan.slots = layout_slots;
      }
   }
   /* Spill until the *current* peak fits, not a fixed slot count: every reload
    * adds a short-lived address and value temporary, so one spilled value does
    * not buy exactly one free register.  The region is sized by how many slots
    * actually fit in shared memory. */
   const unsigned limit =
      forced ? (plan.peak > 1u ? plan.peak - 1u : 0u)
             : (reserve_vgprs < 256 ? 256 - reserve_vgprs : 0);
   const unsigned aligned_shared = (program->shared_size + 15u) & ~15u;
   const unsigned per_slot = total ? total * 4u : 0;
   unsigned slot_cap = 0;
   if (scratch) {
      slot_cap = plan.base < LCO_SCRATCH_MAX_BYTES
                    ? (LCO_SCRATCH_MAX_BYTES - plan.base) / 4u
                    : 0;
   } else if (per_slot && aligned_shared < 16384u) {
      slot_cap = (16384u - aligned_shared) / per_slot;
   }
   /* Temps from this pass onwards are its own: address, reload and store
    * address temporaries.  They must never be victims. */
   const uint32_t original_temps = program->next_temp;
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      char input_haz[192] = {0};
      const bool input_ok =
         lco_verify_hazard_waits(program, input_haz, sizeof(input_haz));
      fprintf(stderr, "ir-spill: input self-check %s: %s%c",
              input_ok ? "ok" : "FAILED", input_ok ? "" : input_haz, 10);
   }
   /* A spill that needs more than this is beyond what this pass should attempt,
    * and an unbounded loop here hangs on programs whose peak barely moves. */
   if (slot_cap > LCO_IR_SPILL_MAX_SLOTS)
      slot_cap = LCO_IR_SPILL_MAX_SLOTS;
   if (shader_lds) {
      /* See the note above: the table goes at the top of the window, leaving
       * the whole front to the shader. */
      const uint64_t region = (uint64_t)per_slot *
                              (forced ? forced : (plan.slots ? plan.slots
                                                             : slot_cap));
      /* A shader that already needs (almost) the whole window leaves no room at
       * the top. */
      if (region == 0 || region > 16384u ||
          program->shared_size == 0 ||
          (uint64_t)aligned_shared + region > 16384u) {
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr,
                    "ir-spill: skipped, the shader addresses LDS and its table"
                    " does not fit the window%c", 10);
         return true;
      }
      plan.base = (unsigned)(16384u - region);
      plan.bytes = (unsigned)region;
      if (plan.slots == 0)
         plan.slots = forced ? forced : slot_cap;
   }

   struct lco_spill_place place = {
      .buffer = scratch,
      .local = local,
      .base = plan.base,
   };
   if (scratch) {
      /* Reserve the whole planned window in the per-invocation size before the
       * first address is built: every address below multiplies the vertex id by
       * this stride, and the driver allocates from what the shader reports.  A
       * slot the pass ends up not using is simply never addressed. */
      place.scratch_size = plan.base + plan.slots * 4u;
      if (place.scratch_size > LCO_SCRATCH_MAX_BYTES) {
         if (error && error_size)
            snprintf(error, error_size,
                     "the spill needs %u scratch bytes per invocation and the"
                     " cap is %u",
                     place.scratch_size, LCO_SCRATCH_MAX_BYTES);
         return false;
      }
      program->scratch_size = place.scratch_size;
      if (!lco_ir_spill_insert_scratch_setup(program, scratch_descriptor_offset,
                                             &place, error, error_size))
         return false;
   }
   /* The LDS carrier addresses slots through the invocation's word offset;
    * computing it once at the entry turns every store and reload into a single
    * immediate add (see lco_ir_spill_insert_lane_word).  The temporary is
    * created after the watermark, so it can never be a victim itself. */
   if (!scratch) {
      if (!lco_ir_spill_insert_lane_word(program, &place.lane_word, error,
                                         error_size))
         return false;
      place.lane_word_valid = true;
   }

   unsigned spilled = 0;
   /* The set of values this pass can actually park, decided once (see
    * lco_ir_spill_dockable_set).  The per-victim checks below stay as a safety
    * net, so the picker does not have to rediscover them by retrying. */
   uint8_t *dockable = lco_ir_spill_dockable_set(program, original_temps, error,
                                                 error_size);
   if (!dockable)
      goto dockable_fail;
   /* Values whose rewrite turned out to be unsound (a reader the definition
    * does not dominate, or no use at all that could be reloaded) are retried
    * past, up to a bounded number per step: stopping instead would give up the
    * whole spill because the *farthest-ending* value happened to be one of
    * them. */
   uint32_t rejected[LCO_IR_SPILL_MAX_SLOTS];
   unsigned rejected_count = 0;
   const unsigned wanted = forced ? forced : slots_wanted;
   while (wanted ? spilled < wanted : spilled < slot_cap) {
      struct lco_live_ranges ranges = {0};
      if (!lco_live_ranges_build(program, &ranges)) {
         lco_live_ranges_finish(&ranges);
         goto dockable_fail;
      }
      /* Stop as soon as the current peak fits: the region's capacity is a limit
       * on the victims, not a target.  Spilling up to the capacity adds reload
       * and address temporaries of its own, which can exceed the file the spill
       * just relieved. */
      if (spilled > 0) {
         unsigned current_peak = 0;
         uint32_t peak_block = 0, peak_instr = 0;
         (void)lco_ir_spill_pressure(program, &ranges, &current_peak,
                                     &peak_block, &peak_instr);
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr, "ir-spill: peak=%u at=%u/%u limit=%u spilled=%u%c",
                    current_peak, peak_block, peak_instr, limit, spilled, 10);
         if (current_peak <= limit) {
            lco_live_ranges_finish(&ranges);
            break;
         }
      }
      /* Spill at the first point over the limit, not at the global peak:
       * allocation fails at the first excess, and parking values that are only
       * live at a later peak leaves that point untouched. */
      uint32_t over_block = at_block, over_instr = at_instr;
      const bool over =
         at_block != UINT32_MAX ||
         lco_ir_spill_first_over(program, &ranges, limit, &over_block,
                                 &over_instr);
      uint32_t victim_value = UINT32_MAX, def_ordinal = UINT32_MAX;
      bool found =
         over && lco_ir_spill_pick_victim(&ranges, program, over_block,
                                          over_instr, original_temps, rejected,
                                          rejected_count, dockable,
                                          &victim_value, &def_ordinal);
      /* Never spill a temporary this pass created.  Its definition is a load
       * whose wait is the check put right after it, and spilling it inserts the
       * store at def + 1 - between that load and its wait - which is invalid IR
       * ("store_sm_b32 reads a reload before its wait"). */
      if (found && victim_value >= original_temps) {
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr, "ir-spill: victim t%u is a spill temporary, stop%c",
                    victim_value, 10);
         found = false;
      }
      size_t def_at = SIZE_MAX;
      uint32_t victim_block = UINT32_MAX;
      if (found) {
         const struct lco_live_range *range =
            &ranges.ranges[ranges.start[victim_value] + def_ordinal];
         victim_block = range->def_block;
         def_at = range->def_instr;
      }
      lco_live_ranges_finish(&ranges);
      if (!found || victim_block >= program->block_count) {
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr,
                    "ir-spill: stop after %u because no victim was usable "
                    "(found=%d over=%d block=%u)%c",
                    spilled, (int)found, (int)over, victim_block, 10);
         break;
      }
      /* A read that precedes the definition in program order (a loop-carried
       * value read at the top of its own block) cannot be reloaded: that read
       * runs before this iteration's store, so it would load the previous
       * iteration's slot contents - or worse, whatever the register holds once
       * the allocator reuses it.  Park a different value instead. */

      /* A read in another block gets its own reload there, and that is only
       * sound when the definition's block dominates the reader: on a path that
       * skips the definition the slot still holds another invocation's
       * value. */
      struct lco_cfg cfg = {0};
      const bool cfg_ok = lco_cfg_build(program, &cfg) && cfg.resolvable &&
                          lco_cfg_compute_idom(&cfg);
      bool readers_ok = cfg_ok;
      for (size_t b = 0; b < program->block_count && readers_ok; ++b) {
         if (b == victim_block)
            continue;
         if (!lco_ir_spill_block_reads(program->blocks[b], victim_value))
            continue;
         readers_ok = lco_cfg_dominates(&cfg, victim_block, b);
      }
      lco_cfg_finish(&cfg);
      if (!readers_ok) {
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr,
                    "ir-spill: victim t%u is read where its definition does not"
                    " dominate, skip%c",
                    victim_value, 10);
         goto reject_victim;
      }
      struct lco_block *block = program->blocks[victim_block];
      last_block = block;
      if (def_at >= block->instruction_count)
         break;
      /* The builder refuses to append after a terminator, because an
       * instruction behind a branch would never execute.  The spill sequence
       * has to be built first and moved into place, so this block's terminator
       * is detached for the rewrite and put back at the end of the iteration
       * (the same shape lco_prepend_entry_setup uses for the entry setup). */
      struct lco_instr *terminator = lco_ir_spill_detach_terminator(block);
      struct lco_index victim = {0};
      for (unsigned d = 0; d < block->instructions[def_at]->num_defs; ++d) {
         const struct lco_index def = block->instructions[def_at]->defs[d];
         if (def.kind == LCO_INDEX_TEMP && def.value == victim_value)
            victim = def;
      }
      if (victim.kind != LCO_INDEX_TEMP) {
         if (terminator && !lco_block_add_instr(block, terminator))
            goto dockable_fail;
         goto reject_victim;
      }
      /* Placement of the store.  It goes right after the definition and, when
       * the definition is a memory read, right after a wait the spill inserts
       * for it: a store that reads the value before the load is guaranteed to
       * have landed is exactly what the hazard checker rejects ("store_sm_b32
       * reads t46 before its wait").  The reload sequences sit at the uses, so
       * the store always precedes the reload that reads its slot; reversing
       * that order makes the reload read the previous iteration's word. */
      const enum lco_wait_class def_wait =
         lco_opcode_infos[block->instructions[def_at]->opcode].wait_class;
      /* A memory definition gets the spill's own wait right after it.  Looking
       * for the definition's check instead puts the store at whatever later
       * check the coalescer left, and at scale that check sits at the
       * register-pressure peak: every store then lands next to the peak, the
       * value stays live up to it, and the spill neither frees the register
       * nor moves the peak.  The check coalescer that runs after this pass
       * drops a redundant wait again. */
      const bool own_wait = def_wait != LCO_WAIT_NONE;
      const size_t store_at = def_at + 1;
      unsigned reloads = 0;
      if (!lco_ir_spill_reload_uses(program, block, victim_value, def_at + 1,
                                    &place, spilled, &reloads))
         goto dockable_fail;
      /* Reads in other blocks, in program order: each needs its own sequence
       * there and its own terminator detach. */
      for (size_t b = 0; b < program->block_count; ++b) {
         if (b == victim_block)
            continue;
         struct lco_block *reader = program->blocks[b];
         if (!lco_ir_spill_block_reads(reader, victim_value))
            continue;
         struct lco_instr *reader_terminator =
            lco_ir_spill_detach_terminator(reader);
         if (!lco_ir_spill_reload_uses(program, reader, victim_value, 0, &place,
                                       spilled, &reloads))
            goto dockable_fail;
         if (reader_terminator &&
             !lco_block_add_instr(reader, reader_terminator))
            goto dockable_fail;
      }

      if (reloads == 0) {
         /* Nothing to rewrite here: the definition's block has no read and no
          * other block reads it either.  Put the terminator back before
          * looking for the next value - leaving it out is invalid IR. */
         if (terminator && !lco_block_add_instr(block, terminator))
            goto dockable_fail;
         goto reject_victim;
      }
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr, "ir-spill[%u/%u]: victim=%u def_at=%zu reloads=%u\n",
                 spilled, plan.slots, victim_value, def_at, reloads);
      /* The store is built in the definition's block, whose terminator is
       * still detached. */
      struct lco_builder builder = lco_builder_init(program, block);
      const struct lco_index store_addr = lco_temp(program, LCO_REG_VGPR);
      const size_t at_store = block->instruction_count;
      bool store_built = true;
      if (own_wait) {
         struct lco_instr *wait = lco_instr_create(LCO_OPCODE_CHECK);
         if (!wait || !lco_block_add_instr(block, wait)) {
            free(wait);
            store_built = false;
         } else {
            wait->is_spill_wait = true;
         }
      }
      store_built = store_built &&
                    (place.buffer
                        ? lco_ir_spill_emit_scratch_address(&builder, store_addr,
                                                            &place, spilled) &&
                             lco_build_store_v_buff_b32(
                                &builder, victim, store_addr, place.descriptor,
                                lco_constant(0))
                        : (place.lane_word_valid
                              ? lco_ir_spill_emit_address_from_lane(
                                   &builder, store_addr, place.lane_word,
                                   plan.base, local, spilled)
                              : lco_ir_spill_emit_address(&builder, store_addr,
                                                          plan.base, local,
                                                          spilled)) &&
                             lco_build_store_sm_b32(&builder, victim,
                                                    store_addr));
      if (!store_built)
         goto dockable_fail;
      block->instructions[block->instruction_count - 1]->is_spill_access = true;
      const size_t store_count = block->instruction_count - at_store;
      struct lco_instr *store_seq[9];
      if (store_count > ARRAY_SIZE(store_seq))
         goto dockable_fail;
      for (size_t k = 0; k < store_count; ++k)
         store_seq[k] = block->instructions[at_store + k];
      block->instruction_count = at_store;
      /* Insert after the definition's own wait, not between them: a load's
       * consumer must not be separated from its check. */
      /* Insert after the definition's wait, wherever it is now: the reload
       * sequences sit at the uses, which can sit directly after the definition
       * and push its check further down, so looking only at def_at + 1 misses
       * it. */
      for (size_t k = 0; k < store_count; ++k)
         if (!lco_block_insert_instr_at(block, store_at + k, store_seq[k]))
            goto dockable_fail;
      /* The store writes the slot and the reload reads it back: two memory
       * operations that have to be ordered against each other.  The reload's
       * own check covers the load, not the store, so the drain goes right
       * after the store.  Without it the load issues while the store is still
       * in flight and reads the slot's previous contents.  The definition
       * dominates every reload, so one wait covers them all; the coalescers
       * still remove it when nothing observes the store. */
      struct lco_instr *store_wait = lco_instr_create(LCO_OPCODE_CHECK);
      if (!store_wait ||
          !lco_block_insert_instr_at(block, store_at + store_count,
                                     store_wait)) {
         free(store_wait);
         goto dockable_fail;
      }
      store_wait->is_spill_wait = true;
      if (terminator && !lco_block_add_instr(block, terminator))
         goto dockable_fail;
      ++spilled;
      continue;
   reject_victim:
      if (rejected_count < ARRAY_SIZE(rejected)) {
         rejected[rejected_count++] = victim_value;
         continue;
      }
      break;
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "ir-spill: done spilled=%u cap=%u limit=%u\n", spilled,
              slot_cap, limit);
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "ir-spill: done spilled=%u cap=%u limit=%u\n", spilled,
              slot_cap, limit);
   /* Diagnostic: the shader is rejected later as "reads <temp> before its
    * wait"; this dump shows every read of a reload temporary and the checks
    * around it, which identifies an escapee. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      char haz[192] = {0};
      const bool ok = lco_verify_hazard_waits(program, haz, sizeof(haz));
      fprintf(stderr, "ir-spill: self-check %s: %s\n", ok ? "ok" : "failed",
              ok ? "" : haz);
      if (!ok) {
         const struct lco_block *block = last_block;
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *st = block->instructions[i];
            if (st->opcode != LCO_OPCODE_STORE_SM_B32)
               continue;
            size_t last_check = SIZE_MAX;
            for (size_t j = i; j-- > 0;)
               if (block->instructions[j]->opcode == LCO_OPCODE_CHECK) {
                  last_check = j;
                  break;
               }
            fprintf(stderr, "  STORE [%zu] src0=t%u src1=t%u last_check=%zu%c", i,
                    st->num_srcs > 0 ? st->srcs[0].value : 0u,
                    st->num_srcs > 1 ? st->srcs[1].value : 0u, last_check, 10);
         }
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            if (instr->opcode == LCO_OPCODE_CHECK) {
               fprintf(stderr, "  [%zu] CHECK\n", i);
               continue;
            }
            for (unsigned s = 0; s < instr->num_srcs; ++s)
               if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                   instr->srcs[s].value >= 300) {
                  fprintf(stderr, "  [%zu] %s src%u=t%u\n", i,
                          lco_opcode_infos[instr->opcode].name, s,
                          instr->srcs[s].value);
                  break;
               }
         }
      }
   }
   if (spilled == 0)
      goto dockable_ok;
   if (!scratch) {
      /* The launch reserves exactly shared_size bytes of LDS.  With the table
       * placed at the top of the window that is not "shared_size + slots": the
       * window has to cover everything up to the table's end, otherwise the
       * spill writes outside the allocation. */
      const uint64_t region_end = (uint64_t)plan.base +
                                  (uint64_t)spilled * per_slot;
      if (region_end > program->shared_size)
         program->shared_size = (uint32_t)region_end;
      program->uses_shared = true;
   }
   if (changed)
      *changed = true;
   /* What the spill cost, for the metrics table: the bytes it reserved in
    * shared memory and how many values it parked.  A shader that spills without
    * a retry reports nothing else. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "ir-spill: parked=%u slots=%u shared=%u%c", spilled,
              plan.slots, program->shared_size, 10);
   goto dockable_ok;
dockable_fail:
   free(dockable);
   return false;
dockable_ok:
   free(dockable);
   return true;
}

/* LDS byte address of spill slot `slot` for this invocation.  A slot
 * holds one 32-bit word per invocation, so the slot table is
 * `local_size * 4` bytes per slot (the stride) and the invocation adds its own
 * word inside it:
 *     base + slot * stride + lane * 4
 * with lane = v0 (the invocation's lane id inside the workgroup).  Emitted as
 *     v_mov_b32    addr, v0
 *     v_sll_b32    addr, addr, 2
 *     v_add_imm_u32 addr, addr, base + slot * stride
 * The immediate is 16 bits wide; base and the whole slot table stay under the
 * 16 KiB shared-memory limit, so the sum always fits and a larger request is a
 * programming error reported as false.
 *
 * A per-slot stride of 4 makes every slot's lane l share a word with slot+1's
 * lane l-1, so a reload in a later slot reads a value another slot parked. */
bool
lco_ir_spill_emit_address(struct lco_builder *builder, struct lco_index addr,
                          unsigned base, const unsigned local[3],
                          unsigned slot)
{
   const unsigned local_x = local[0] ? local[0] : 1u;
   const unsigned local_y = local[1] ? local[1] : 1u;
   const unsigned local_z = local[2] ? local[2] : 1u;
   const uint64_t stride = (uint64_t)local_x * local_y * local_z * 4u;
   const uint64_t offset = base + (uint64_t)slot * stride;
   if (offset > 0xffffu)
      return false;
   if (!lco_build_v_mov_b32(builder, addr, lco_fixed(LCO_REG_VGPR, 0)))
      return false;
   /* local invocation id = v0 + local_x * (v1 + local_y * v2) */
   if (local_y > 1 || local_z > 1) {
      if (!lco_build_v_mad_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 1),
                               lco_constant(local_x), addr))
         return false;
   }
   if (local_z > 1) {
      if (!lco_build_v_mad_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 2),
                               lco_constant(local_x * local_y), addr))
         return false;
   }
   return lco_build_v_sll_b32(builder, addr, addr, lco_constant(2)) &&
          lco_build_v_add_imm_u32(builder, addr, addr,
                                  lco_constant((unsigned)offset));
}

static bool
lco_opcode_clobbers_lane_masks(enum lco_opcode opcode, bool samples,
                                bool flat)
{
   const uint8_t clobber = lco_opcode_infos[opcode].lane_mask_clobber;
   /* Which memory accesses clobber the lane masks.  Sampler instructions are
    * not treated as clobbering, which removes the hazard masks of texture-heavy
    * shaders; buffer loads and stores do clobber.  LOONG_MASK_HAZARD_SAMPLES=1
    * restores the wider rule that counts sampler accesses as clobbering.
    *
    * The lane masks stay live across flat loads/stores, atomics, shared
    * accesses and sampler instructions; a buffer access is the case that
    * redefines them. */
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


/* The buffer class is a graphics-stage rule: compute has no case of a buffer
 * access clearing a lane mask, and retaining those saves exhausts the compute
 * spill-slot budget. */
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
   for (size_t i = 0; i < slots->count; ++i) {
      if (slots->slots[i].temp >= program->next_temp) {
         free(slot_indices);
         return false;
      }
      slot_indices[slots->slots[i].temp] = i + 1;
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
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= program->next_temp ||
                !slot_indices[def.value])
               continue;
            struct lco_lane_spill_slot *slot =
               &slots->slots[slot_indices[def.value] - 1];
            if (pos < slot->start) {
               slot->start = pos;
               slot->start_block = b;
            }
            if (pos > slot->end) {
               slot->end = pos;
               slot->end_block = b;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= program->next_temp ||
                !slot_indices[src.value])
               continue;
            struct lco_lane_spill_slot *slot =
               &slots->slots[slot_indices[src.value] - 1];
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

/* The live array is sorted by temp once per pass: a linear search per def/use
 * lookup would be O(instructions x masks). */
static int
lco_mask_spill_live_cmp(const void *a, const void *b)
{
   const struct lco_mask_spill_live *x = a;
   const struct lco_mask_spill_live *y = b;
   return x->temp < y->temp ? -1 : x->temp > y->temp;
}

static size_t
lco_mask_spill_find_index(const struct lco_mask_spill_live *lives,
                          size_t live_count, uint32_t temp)
{
   size_t lo = 0, hi = live_count;
   while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (lives[mid].temp < temp)
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo < live_count && lives[lo].temp == temp ? lo : SIZE_MAX;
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
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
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
 *
 * LCO_SPILL_SLOT_CHECK=warn keeps the layout decision and reports each
 * disagreement; =exact makes this function the decision.  Unset leaves bytes
 * unchanged. */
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
      if (!lco_block_successors(program, queue[head++], successors))
         continue;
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
   /* Opt-in exact reuse check; see lco_spill_block_reaches_range().  "warn"
    * keeps the layout decision and reports disagreements, "exact" refuses the
    * reuse.  The p1 probe keeps its own rule. */
   const char *slot_check = lco_flag_value(LCO_FLAG_SPILL_SLOT_CHECK);
   const bool slot_check_exact = slot_check && strcmp(slot_check, "exact") == 0;
   const bool slot_check_warn = slot_check && strcmp(slot_check, "warn") == 0;
   if (lco_debug_enabled(LCO_DEBUG_SPILL))
      fprintf(stderr, "loongvk:   spill t%u span [%zu,%zu] slots=%zu\n",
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
      if (slot_free && !probe_p1 && (slot_check_exact || slot_check_warn) &&
          lco_spill_block_reaches_range(program, start_block,
                                        slots[i].start_block,
                                        slots[i].end_block)) {
         /* The layout rule approved a reuse that the real CFG forbids: a save
          * of the new value can reach a block of the old value's interval, so
          * the reload may read the overwritten slot. */
         if (slot_check_warn)
            fprintf(stderr,
                    "loongvk: lane mask slot %zu looks free by layout but a save"
                    " in bb%zu can reach its interval bb%zu..bb%zu (t%u)\n",
                    i, start_block, (size_t)slots[i].start_block,
                    (size_t)slots[i].end_block, live->temp);
         if (slot_check_exact)
            slot_free = false;
      }
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr, "loongvk:     slot t%u [%zu,%zu] %s\n",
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
      for (size_t i = 0; i < *slot_count; ++i)
         if (slots[i].start != SIZE_MAX &&
             !(end < slots[i].start || start > slots[i].end)) {
            if (error && error_size)
               snprintf(error, error_size,
                        "LCO_MASK_SAVE_P1 cannot hold two live saved masks");
            /* A clean refusal, not a resource failure: the driver must report
             * "unsupported", never out-of-memory. */
            program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
            return false;
         }
      if (*slot_count == slot_capacity) {
         /* Growing the table here would only repeat the same refusal on every
          * retry and end in a bogus out-of-memory; the probe needs one slot. */
         if (error && error_size)
            snprintf(error, error_size,
                     "LCO_MASK_SAVE_P1 cannot allocate another slot");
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
      spill = lco_temp(program, LCO_REG_SGPR);
      slots[*slot_count] = (struct lco_lane_spill_slot) {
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
      if (!lco_instr_set_src(use_instr, use->src, fresh))
         goto invalid;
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



/* A real sink of a mask definition to its use is deliberately not implemented
 * here.  It would have to move a definition across arbitrary instructions, and
 * the compiler's only lane-mask clobber model is the generated
 * lane_mask_clobber class in the opcode table, whose real LG200 clobber set is
 * not established.  Moving a compare past an instruction that clears the active
 * masks would silently drop lanes, so the transformation waits for that model
 * instead of guessing it. */

/* Fallback for a program whose control-flow graph cannot be decoded or whose
 * dominator tree cannot be built.  A backward branch target starts a loop, and
 * a value defined before that target and used anywhere between the target and
 * the branch is pinned.  It is kept only because the CFG-accurate
 * lco_cfg_use_is_loop_carried() cannot answer a question about a graph without
 * a dominator tree. */
static void
lco_remat_mark_by_index(const struct lco_program *program, const bool *remat,
                        const uint32_t *def_block, bool *needed)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block->instruction_count)
         continue;
      const struct lco_instr *tail =
         block->instructions[block->instruction_count - 1];
      uint32_t target = UINT32_MAX;
      if (tail->opcode == LCO_OPCODE_B && tail->num_srcs)
         target = tail->srcs[0].value;
      else if ((tail->opcode == LCO_OPCODE_CB ||
                tail->opcode == LCO_OPCODE_CZB) &&
               tail->num_srcs >= 2)
         target = tail->srcs[1].value;
      if (target == UINT32_MAX || target > b ||
          target >= program->block_count)
         continue;
      for (size_t u = target; u <= b; ++u) {
         const struct lco_block *body = program->blocks[u];
         for (size_t i = 0; i < body->instruction_count; ++i) {
            const struct lco_instr *instr = body->instructions[i];
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_TEMP &&
                   src.value < program->next_temp && remat[src.value] &&
                   def_block[src.value] < target)
                  needed[src.value] = true;
            }
         }
      }
   }
}

/* Constants hoisted out of a loop hold a vector register for the whole loop: a
 * definition before a back-edge target whose value is used inside the loop has
 * to survive every iteration, so the allocator pins it and never releases the
 * slot.  A v_mov_imm_b32 has no sources, so re-issuing it at each use is
 * equivalent and lets the register be reused instead.
 *
 * Only the immediate form is rewritten here; a v_mov_b32 from a scalar would
 * need that scalar's liveness checked at the sink point.
 *
 * The pressure mode extends the same rewrite to register pressure.  With
 * LCO_REMAT_PRESSURE=1 a value defined in a different block is rebuilt at its
 * uses when the use block's peak for that class reaches the file limit.  That
 * mode additionally admits the scalar immediate and the register-copy forms
 * (v_mov_b32/s_mov_b32 of a single-definition temporary); a fixed-register
 * source is never taken because it could be clobbered before the use.  The
 * default pipeline does not read the variable, so its bytes stay unchanged.
 *
 * Each rewritten use gets a fresh temporary defined immediately in front of
 * it, which makes the original definition dead - the allocator releases a
 * zero-use definition where it is defined. */
/* A rebuilt use reads the candidate's source again, so the source must hold
 * the same value at every use.  A constant always does; a temporary does only
 * when it has exactly one definition - the pass preserves the SSA invariant,
 * so that definition dominates every use.  A multi-definition source (the
 * de-SSA subset the validator accepts) can be redefined between the original
 * copy and the use, and the rebuild would read the new value.  Fixed-register
 * sources are never candidates for the same reason. */
static bool
lco_remat_source_stable(const struct lco_index *def_src,
                        const uint32_t *def_count, uint32_t temp_count,
                        uint32_t temp)
{
   const struct lco_index src = def_src[temp];
   if (src.kind == LCO_INDEX_CONSTANT)
      return true;
   return src.kind == LCO_INDEX_TEMP && src.value < temp_count &&
          def_count[src.value] == 1;
}

static bool
lco_rematerialize(struct lco_program *program, bool force_pressure)
{
   if (!program || !program->next_temp || program->block_count < 2)
      return true;

   const uint32_t temp_count = program->next_temp;
   const bool pressure_mode =
      force_pressure || lco_env_flag("LCO_REMAT_PRESSURE");
   const struct lco_instr **def_instr =
      calloc(temp_count, sizeof(*def_instr));
   uint32_t *def_block = malloc(temp_count * sizeof(*def_block));
   uint32_t *def_count = calloc(temp_count, sizeof(*def_count));
   struct lco_index *def_src = calloc(temp_count, sizeof(*def_src));
   uint16_t *def_opcode = calloc(temp_count, sizeof(*def_opcode));
   uint8_t *def_class = calloc(temp_count, sizeof(*def_class));
   bool *remat = calloc(temp_count, sizeof(*remat));
   bool *needed = calloc(temp_count, sizeof(*needed));
   bool any_remat = false;
   if (!def_instr || !def_block || !def_count || !def_src || !def_opcode ||
       !def_class || !remat || !needed) {
      free(def_instr);
      free(def_block);
      free(def_count);
      free(def_src);
      free(def_opcode);
      free(def_class);
      free(remat);
      free(needed);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value < temp_count)
               ++def_count[instr->defs[d].value];
      }
   }

   /* The first definition of every temporary is the definition side of the
    * liveness view, shared with the allocator's pin pass (lco_first_defs). */
   lco_first_defs(program, def_instr, def_block, NULL);
   for (uint32_t t = 0; t < temp_count; ++t) {
      const struct lco_instr *instr = def_instr[t];
      /* The definition recorded above is the first one.  A temporary with
       * more than one definition is not SSA, so that first definition does not
       * describe the value a later use reads; rebuilding the use from it
       * would read a stale constant.  (Mask emission's merged values are
       * exactly this shape: a defining zero for the validity check, then one
       * select per exit.) */
      if (def_count[t] != 1)
         continue;
      if (!instr || instr->num_srcs != 1 || instr->num_defs != 1 ||
          instr->defs[0].kind != LCO_INDEX_TEMP)
         continue;
      const struct lco_index src = instr->srcs[0];
      /* The vector immediate is the form the loop-carried rewrite handles.
       * Pressure mode additionally takes the scalar
       * immediate and the register-copy forms: a v_mov_b32/s_mov_b32 of a
       * single-definition temporary is safe to rebuild because the source
       * still holds that value at every dominated use.  A fixed-register
       * source is never taken: the register could be clobbered between the
       * original copy and its use, and the rebuild would read the new value. */
      const bool vector_imm = instr->opcode == LCO_OPCODE_V_MOV_IMM_B32 &&
                              src.kind == LCO_INDEX_CONSTANT;
      bool candidate = vector_imm;
      bool scalar = false;
      if (pressure_mode && !candidate) {
         switch (instr->opcode) {
         case LCO_OPCODE_S_MOV_IMM_B32:
            candidate = src.kind == LCO_INDEX_CONSTANT;
            scalar = true;
            break;
         case LCO_OPCODE_V_MOV_B32:
         case LCO_OPCODE_S_MOV_B32:
            candidate = src.kind == LCO_INDEX_CONSTANT ||
                        (src.kind == LCO_INDEX_TEMP && src.value < temp_count);
            scalar = instr->opcode == LCO_OPCODE_S_MOV_B32;
            break;
         default:
            break;
         }
      }
      if (!candidate)
         continue;
      const enum lco_reg_class reg_class = instr->defs[0].reg_class;
      if (reg_class != (scalar ? LCO_REG_SGPR : LCO_REG_VGPR))
         continue;
      remat[t] = true;
      def_src[t] = src;
      def_opcode[t] = (uint16_t)instr->opcode;
      def_class[t] = (uint8_t)reg_class;
      any_remat = true;
   }

   /* Only values whose definition sits before a loop body they are used in are
    * pinned, so only those need rewriting.  The predicate is the allocator's
    * own (lco_cfg_use_is_loop_carried()), the same one the lane-mask spiller
    * consults, so this pass and the allocator cannot drift apart.  The per-use
    * query stays as the specification when the summary's own tables cannot be
    * allocated; unlike the allocator's pin pass there is no interval state
    * here, so both answers agree for the rematerializable subset (every
    * candidate has a definition).  A graph that cannot be decoded is a compile
    * failure.  A program with no rematerializable move never builds the
    * graph. */
   if (any_remat) {
      /* One bulk pass instead of one per-use query. */
      bool *carried = calloc(temp_count, sizeof(*carried));
      const bool carried_ok =
         carried &&
         lco_program_mark_loop_carried(program, def_block, carried, NULL);
      if (carried_ok) {
         for (size_t b = 0; b < program->block_count; ++b) {
            const struct lco_block *block = program->blocks[b];
            for (size_t i = 0; i < block->instruction_count; ++i) {
               const struct lco_instr *instr = block->instructions[i];
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                      !remat[src.value] || needed[src.value])
                     continue;
                  if (carried[src.value] &&
                      lco_remat_source_stable(def_src, def_count, temp_count,
                                              src.value))
                     needed[src.value] = true;
               }
            }
         }
      } else {
         struct lco_cfg cfg;
         memset(&cfg, 0, sizeof(cfg));
         if (lco_cfg_build(program, &cfg) && lco_cfg_compute_idom(&cfg)) {
            for (size_t b = 0; b < program->block_count; ++b) {
               const struct lco_block *block = program->blocks[b];
               for (size_t i = 0; i < block->instruction_count; ++i) {
                  const struct lco_instr *instr = block->instructions[i];
                  for (unsigned s = 0; s < instr->num_srcs; ++s) {
                     const struct lco_index src = instr->srcs[s];
                     if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                         !remat[src.value] || needed[src.value])
                        continue;
                     const size_t db = def_block[src.value] == UINT32_MAX
                                          ? SIZE_MAX
                                          : (size_t)def_block[src.value];
                     if (lco_cfg_use_is_loop_carried(program, &cfg, src, db, b, i) &&
                         lco_remat_source_stable(def_src, def_count,
                                                 temp_count, src.value))
                        needed[src.value] = true;
                  }
               }
            }
         } else {
            /* The CFG build and the dominator tree only fail on allocation,
             * and a fallback would make the generated code depend on memory
             * pressure.  Refuse instead of changing the output. */
            lco_cfg_finish(&cfg);
            free(carried);
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            return false;
         }
         lco_cfg_finish(&cfg);
      }
      free(carried);
   }

   /* A constant defined before a block whose class peak reaches the file limit
    * keeps its register across that block.  Rebuilding
    * the immediate at the use makes the original definition dead -- the
    * "rematerialize instead of spill" half of the pre-RA spill plan.  It needs
    * no scratch slot and no ABI carrier, so it applies to every stage.
    * Opt-in: LCO_REMAT_PRESSURE=1 keeps the default pipeline byte-identical. */
   if (any_remat && pressure_mode) {
      struct lco_live_pressure pressure;
      if (!lco_live_pressure_build(program, &pressure)) {
         free(def_instr);
         free(def_block);
         free(def_count);
         free(def_src);
         free(def_opcode);
         free(def_class);
         free(remat);
         free(needed);
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      if (pressure.resolvable) {
         static const uint32_t class_limit[LCO_REG_CLASS_COUNT] = {
            [LCO_REG_SGPR] = LCO_ABI_ORDINARY_SGPR_COUNT,
            [LCO_REG_VGPR] = LCO_ABI_VISIBLE_VGPR_COUNT,
         };
         bool *blocked = calloc(temp_count, sizeof(*blocked));
         if (!blocked) {
            lco_live_pressure_finish(&pressure);
            free(def_instr);
            free(def_block);
            free(def_count);
            free(def_src);
            free(def_opcode);
            free(def_class);
            free(remat);
            free(needed);
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            return false;
         }
         /* A descriptor base names an implicit base+1.. window; replacing the
          * base alone would leave that window reading unrelated temporaries. */
         for (size_t b = 0; b < program->block_count; ++b) {
            const struct lco_block *block = program->blocks[b];
            for (size_t i = 0; i < block->instruction_count; ++i) {
               const struct lco_instr *instr = block->instructions[i];
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.kind == LCO_INDEX_TEMP && src.value < temp_count &&
                      remat[src.value] &&
                      lco_descriptor_width(instr, s) > 1)
                     blocked[src.value] = true;
               }
            }
         }
         for (size_t b = 0; b < program->block_count; ++b) {
            const uint32_t *peak =
               &pressure.block_peak[b * LCO_REG_CLASS_COUNT];
            const struct lco_block *block = program->blocks[b];
            for (size_t i = 0; i < block->instruction_count; ++i) {
               const struct lco_instr *instr = block->instructions[i];
               for (unsigned s = 0; s < instr->num_srcs; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                      !remat[src.value] || blocked[src.value] ||
                      needed[src.value] || def_count[src.value] != 1)
                     continue;
                  const uint8_t reg_class = def_class[src.value];
                  if (reg_class >= LCO_REG_CLASS_COUNT ||
                      !class_limit[reg_class] ||
                      peak[reg_class] < class_limit[reg_class] ||
                      def_block[src.value] == (uint32_t)b)
                     continue;
                  if (!lco_remat_source_stable(def_src, def_count, temp_count,
                                               src.value))
                     continue;
                  needed[src.value] = true;
               }
            }
         }
         free(blocked);
      }
      lco_live_pressure_finish(&pressure);
   }

   bool success = true;
   unsigned inserted = 0;
   for (size_t b = 0; success && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      const size_t count_b = block->instruction_count;
      /* Count the refill moves this block needs.  Inserting each one with
       * lco_block_insert_at() shifts the rest of the block, which is quadratic
       * in a loop body that reads a hoisted constant many times.  The array is
       * built in one pass instead. */
      size_t extra = 0;
      for (size_t i = 0; i < count_b; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         unsigned count = 0;
         for (unsigned s = 0; s < instr->num_srcs && count < 16; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind == LCO_INDEX_TEMP && src.value < temp_count &&
                needed[src.value])
               ++count;
         }
         extra += count;
      }
      if (!extra)
         continue;
      struct lco_instr **out = malloc((count_b + extra) * sizeof(*out));
      if (!out) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         success = false;
         break;
      }
      size_t w = 0;
      for (size_t i = 0; i < count_b; ++i) {
         struct lco_instr *instr = block->instructions[i];
         struct lco_index fresh[16];
         unsigned count = 0;
         for (unsigned s = 0; s < instr->num_srcs && count < 16; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                !needed[src.value])
               continue;
            const enum lco_reg_class reg_class = def_class[src.value];
            const struct lco_index value = lco_temp(program, reg_class);
            struct lco_instr *move =
               lco_instr_create((enum lco_opcode)def_opcode[src.value]);
            if (!move || value.kind != LCO_INDEX_TEMP ||
                !lco_instr_set_def(move, 0, value) ||
                !lco_instr_set_src(move, 0, def_src[src.value])) {
               free(move);
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               success = false;
               break;
            }
            out[w++] = move;
            ++inserted;
            fresh[count++] = value;
         }
         if (!success) {
            free(out);
            break;
         }
         /* The moves sit immediately before the instruction, as they did when
          * each was inserted at the instruction's own position. */
         unsigned next = 0;
         for (unsigned s = 0; s < instr->num_srcs && next < count; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count ||
                !needed[src.value])
               continue;
            instr->srcs[s] = fresh[next++];
         }
         out[w++] = instr;
      }
      if (!success) {
         free(out);
         break;
      }
      free(block->instructions);
      block->instructions = out;
      block->instruction_count = w;
      block->instruction_capacity = count_b + extra;
   }

   if (lco_flag_value(LCO_FLAG_REMAT_REPORT) && inserted) {
      unsigned marked = 0;
      for (uint32_t t = 0; t < temp_count; ++t)
         marked += needed[t] ? 1 : 0;
      fprintf(stderr,
              "loongvk: remat marked %u value(s), inserted %u move(s)\n",
              marked, inserted);
   }
   free(def_instr);
   free(def_block);
   free(def_count);
   free(def_src);
   free(def_opcode);
   free(def_class);
   free(remat);
   free(needed);
   return success;
}

bool
lco_rematerialize_loop_constants(struct lco_program *program)
{
   return lco_rematerialize(program, false);
}

/* The pre-RA retry path: a shader that failed allocation with a full file gets
 * one rebuild with the pressure marking forced, no environment involved. */
bool
lco_rematerialize_pressure(struct lco_program *program)
{
   return lco_rematerialize(program, true);
}

bool
lco_spill_lane_masks(struct lco_program *program, char *error,
                     size_t error_size)
{
   if (lco_debug_enabled(LCO_DEBUG_SPILL))
      fprintf(stderr, "loongvk: lane mask spill entry stage=%d temps=%u\n",
              (int)program->stage, program->next_temp);
   uint32_t *spill_temps = NULL;
   size_t spill_temp_count = 0;
   size_t spill_temp_capacity = 0;
   unsigned rounds = 0;
   size_t last_peak = 0;
   /* Each pass spills at most one mask and the program has finitely many, so
    * iterate until both the peak and the clobber rule are satisfied.  The
    * budget cannot be a small fixed number: a shader can spill one v_cmp mask
    * per pass and hold hundreds of them.  A pass that spills nothing ends the
    * loop instead. */
   /* Bounded save budget.  Recomputing or moving a compare instead of saving
    * the mask does not work: the hardware evaluates a compare under the lane
    * mask the instruction selects, so a mask recomputed at the use can come
    * back empty, which is the same reason the VGPR round trip is unusable.
    *
    * The bound guards against a pathological shader stalling pipeline creation;
    * it is not a correctness limit.  A shader that needs at most the bound
    * takes exactly the same spills and compiles to the same program, so raising
    * it can only affect shaders that fail to compile today.
    * LOONG_LANE_SPILL_SAVES overrides the bound. */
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
         fprintf(stderr, "loongvk: lane mask collect: live=%zu pass=%u\n",
                 live_count, pass);
      if (!live_count) {
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         return true;
      }
      qsort(lives, live_count, sizeof(*lives), lco_mask_spill_live_cmp);
      if (!lco_lane_spill_slots_refresh(program, &spill_slots)) {
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory refreshing lane mask spill slots");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      /* Bounded, and deliberately no larger than the budget above: a shader
       * that needs hundreds of spills is one whose pipeline should fail rather
       * than stall the application inside the compiler.  The hazard test above
       * only spills masks that really cross a clobbering instruction, so this
       * bound rarely binds. */
      /* A pass spills at most one mask and only masks that really cross a
       * clobbering instruction are candidates.  Saving dozens of masks pushes
       * the program past the eight-bit VGPR destination field ('v_mul_f32
       * requires an 8-bit VGPR destination and VOP sources'), so the number of
       * real saves stays bounded.  Moving a compare down to its use would
       * remove the hazard without a save, but that transformation needs the
       * complete lane-mask clobber model (see the note above) and is not
       * implemented. */
      /* Linear scan over the layout: a mask is live from its definition
       * until its last use; the peak must fit the four-mask file. */
      /* A mask has one live range but a phi destination gets one definition
       * site per predecessor, and the scan below appends one active entry per
       * definition site.  Size the array by the total number of definition
       * sites, not by the number of live masks. */
      size_t active_capacity = 0;
      for (size_t k = 0; k < live_count; ++k)
         active_capacity += lives[k].def_count;
      size_t *active =
         active_capacity ? calloc(active_capacity, sizeof(*active)) : NULL;
      size_t active_count = 0;
      size_t *remaining = calloc(live_count, sizeof(*remaining));
      /* Pressure candidates scheduled in this pass.  ACO makes every spill
       * decision in one traversal (spill_block() walks each block once and
       * inserts all the spills it needs); this array is what lets the scan
       * below schedule every mask a pass would have spilled instead of
       * restarting the whole analysis for each one. */
      struct lco_mask_spill_live **peak_batch =
         live_count ? malloc(live_count * sizeof(*peak_batch)) : NULL;
      size_t peak_count = 0;
      if ((active_capacity && !active) || (live_count && !remaining) ||
          (live_count && !peak_batch)) {
         free(active);
         free(remaining);
         free(peak_batch);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         if (error && error_size)
            snprintf(error, error_size,
                     "out of memory tracking lane mask liveness");
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return false;
      }
      for (size_t k = 0; k < live_count; ++k)
         remaining[k] = lives[k].use_count + lives[k].save_use_count;
      size_t peak = 0;
      rounds++;
      struct lco_mask_spill_live *candidate = NULL;
      for (size_t b = 0; b < program->block_count; ++b) {
         struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP ||
                   def.reg_class != LCO_REG_LANE_MASK)
                  continue;
               /* A live range occupies ONE register, so append it once, at the
                * first definition site reached.  A phi destination has one
                * definition site per predecessor (the same SSA value is written
                * on each incoming edge), while the removal below runs once per
                * live range, so appending one entry per site leaves a stale
                * entry in `active` for the rest of the scan and overstates the
                * peak by one per extra definition site.
                *
                * This can only lower the reported peak, and the direction is
                * safe: under-spilling surfaces as a loud allocator error, never
                * as a silently wrong result. */
               const size_t found_k =
                  lco_mask_spill_find_index(lives, live_count, def.value);
               if (found_k != SIZE_MAX) {
                  bool already_active = false;
                  for (size_t a = 0; a < active_count; ++a) {
                     if (active[a] == found_k) {
                        already_active = true;
                        break;
                     }
                  }
                  if (!already_active && remaining[found_k] != SIZE_MAX &&
                      active_count < active_capacity)
                     active[active_count++] = found_k;
                  /* A mask whose uses all precede this definition in layout
                   * order - a loop-carried value - is appended here with
                   * remaining[k] already zero, so no later use removes it and
                   * it stays active to the end of the scan.  That is the
                   * intended conservative direction: the value really does
                   * cross the back edge, and a linear scan cannot end its
                   * occupancy at the loop exit.  Over-counting can only cause
                   * an extra save or a loud "register file exhausted", never a
                   * silently wrong program. */
               }
               /* The allocator consumes all sources of an instruction
                * before its definitions, but releases them only after
                * the definitions, so the peak of a definition point
                * includes both the newly defined mask and every live
                * source mask. */
               /* Batched pressure relief: while the model reports more live
                * masks than the register file holds, schedule the furthest-live
                * one and remove it from the simulated active set, all in this
                * one scan.  Scheduling one mask per pass instead would throw
                * the analysis away and cost one full pass per mask.  Marking a
                * scheduled mask with a remaining[] sentinel keeps a later phi
                * definition from re-adding it, so no mask is ever scheduled
                * twice in a pass.  If nothing spillable is left the residual
                * pressure
                * stays above capacity and the pass reports "register file
                * exhausted", exactly as before. */
               if (active_count >= lco_lane_mask_capacity(program)) {
                  const unsigned capacity = lco_lane_mask_capacity(program);
                  while (active_count >= capacity) {
                     size_t best = SIZE_MAX;
                     size_t best_last = 0;
                     for (size_t a = 0; a < active_count; ++a) {
                        const size_t k = active[a];
                        if (remaining[k] == SIZE_MAX ||
                            lco_mask_spill_is_reload(&lives[k], spill_temps,
                                                     spill_temp_count))
                           continue;
                        /* A mask defined by this instruction has not
                         * occupied a register before the definition point.
                         * Spilling it would only reinsert another reload at
                         * the same point and never lower the peak. */
                        bool defined_here = false;
                        for (size_t t = 0; t < lives[k].def_count; ++t) {
                           if (lives[k].def_sites[t].instruction == instr) {
                              defined_here = true;
                              break;
                           }
                        }
                        if (defined_here)
                           continue;
                        if (best == SIZE_MAX ||
                            lives[k].last_use > best_last) {
                           best_last = lives[k].last_use;
                           best = k;
                        }
                     }
                     if (best == SIZE_MAX)
                        break;
                     remaining[best] = SIZE_MAX;
                     peak_batch[peak_count++] = &lives[best];
                     for (size_t a = 0; a < active_count; ++a) {
                        if (active[a] == best) {
                           active[a] = active[--active_count];
                           break;
                        }
                     }
                  }
               }
               if (active_count > peak)
                  peak = active_count;
            }
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP ||
                   src.reg_class != LCO_REG_LANE_MASK)
                  continue;
               const size_t use_k =
                  lco_mask_spill_find_index(lives, live_count, src.value);
               if (use_k != SIZE_MAX && remaining[use_k] &&
                   remaining[use_k] != SIZE_MAX && !--remaining[use_k]) {
                  for (size_t a = 0; a < active_count; ++a) {
                     if (active[a] == use_k) {
                        active[a] = active[--active_count];
                        break;
                     }
                  }
               }
            }
            /* A dead secondary definition still needs an output selector for
             * this instruction, but it has no lifetime after the definition
             * point.  Keeping it active would accumulate unused carry masks
             * across the whole block and manufacture register pressure. */
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP ||
                   def.reg_class != LCO_REG_LANE_MASK)
                  continue;
               const size_t dead_k =
                  lco_mask_spill_find_index(lives, live_count, def.value);
               if (dead_k != SIZE_MAX && !lives[dead_k].use_count) {
                  for (size_t a = 0; a < active_count; ++a) {
                     if (active[a] == dead_k) {
                        active[a] = active[--active_count];
                        break;
                     }
                  }
               }
            }
         }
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
      covered = false;
      if (live_count && !hazards) {
         free(active);
         free(remaining);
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
         free(active);
         free(remaining);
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
         free(active);
         free(remaining);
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
            fprintf(stderr, "loongvk: hazard scan t%u uses=%zu reload=%d\n",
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
      last_peak = peak;
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr,
                 "loongvk:   hazard scan: %zu masks, %zu hazards, %zu pressure"
                 " candidates, covered=%d (%s)\n",
                 live_count, hazard_count, peak_count, (int)covered,
                 save_op_name);
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr,
                 "loongvk: lane mask spill round %u residual peak %zu (%s)"
                 " masks=%zu pin=%s pressure=%zu hazards=%zu program=%p\n",
                 rounds, peak,
                 peak >= lco_lane_mask_capacity(program) ? "register pressure"
                                                         : "no long range",
                 live_count, candidate ? "yes" : "no", peak_count, hazard_count,
                 (void *)program);
      if (lco_debug_enabled(LCO_DEBUG_SPILL)) {
         const struct lco_mask_spill_live *c =
            peak_count ? peak_batch[0]
                       : (candidate ? candidate
                                    : (hazard_count ? hazards[0] : NULL));
         if (c && c->use_count) {
            const struct lco_mask_spill_use *u = &c->uses[c->use_count - 1];
            fprintf(stderr,
                    "loongvk:     candidate t%u def bb%zu/%zu use bb%zu/%zu"
                    " (uses %zu, hazard=%s)\n",
                    c->temp, c->def_block, c->def_instr, u->block, u->instr,
                    c->use_count, hazard_op_name);
         } else {
            fprintf(stderr, "loongvk:     candidate none\n");
         }
      }
      /* Even when the peak fits, spill a lane mask the allocator would pin.
       * A pinned slot is never released, so one pinned mask starves the
       * four-register file while this pass reports a peak that fits. */
      if (!peak_count && !hazard_count &&
          peak < lco_lane_mask_capacity(program) && !candidate) {
         /* Use the all-temporaries form of the allocator's own query: the
          * per-use form scans every block for every use, and
          * lco_program_mark_loop_carried is the bulk specification the
          * allocator itself consumes. */
         const uint32_t ntemps = program->next_temp;
         uint32_t *def_block =
            ntemps ? malloc(ntemps * sizeof(*def_block)) : NULL;
         bool *carried = ntemps ? calloc(ntemps, sizeof(*carried)) : NULL;
         const bool summary_ok =
            !ntemps ||
            (def_block && carried &&
             lco_first_defs(program, NULL, def_block, NULL) &&
             lco_program_mark_loop_carried(program, def_block, carried, NULL));
         if (!summary_ok) {
            /* Not spilling a mask the allocator will pin changes the code the
             * compiler emits.  Under memory pressure that has to be a failure,
             * not a different but equally "valid" program. */
            free(def_block);
            free(carried);
            free(hazards);
            free(peak_batch);
            free(active);
            free(remaining);
            lco_mask_spill_lives_free(lives, live_count);
            lco_lane_spill_slots_finish(&spill_slots);
            free(spill_temps);
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            if (error && error_size)
               snprintf(error, error_size,
                        "out of memory predicting pinned lane masks");
            return false;
         }
         for (size_t k = 0; k < live_count && !candidate; ++k) {
            if (!lives[k].use_count ||
                lives[k].temp >= ntemps ||
                lco_mask_spill_is_reload(&lives[k], spill_temps,
                                         spill_temp_count))
               continue;
            if (carried[lives[k].temp])
               candidate = &lives[k];
         }
         free(def_block);
         free(carried);
      }
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr,
                 "loongvk: lane mask scan: live=%zu peak=%zu capacity=%u "
                 "hazards=%zu scheduled=%zu\n",
                 live_count, peak, lco_lane_mask_capacity(program),
                 hazard_count, peak_count);
      if (!peak_count && !hazard_count &&
          peak < lco_lane_mask_capacity(program) && !candidate) {
         free(hazards);
         free(peak_batch);
         free(active);
         free(remaining);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         return true;
      }
      if (!peak_count && !hazard_count && !candidate) {
         free(hazards);
         free(peak_batch);
         free(active);
         free(remaining);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
         if (error && error_size)
            snprintf(error, error_size,
                     "lane mask register file exhausted");
         return false;
      }
      /* The pressure scan may have scheduled many masks (ACO relieves the
       * whole block's pressure in one traversal); otherwise the whole hazard
       * batch goes in this pass.  Refresh the slot ranges before every
       * rewrite because the rewrite inserts instructions and the reuse test
       * compares global positions. */
      struct lco_mask_spill_live *single_batch[1];
      struct lco_mask_spill_live **batch;
      size_t batch_count;
      if (peak_count) {
         batch = peak_batch;
         batch_count = peak_count;
      } else if (hazard_count) {
         batch = hazards;
         batch_count = hazard_count;
      } else {
         single_batch[0] = candidate;
         batch = single_batch;
         batch_count = 1;
      }
      if (lco_debug_enabled(LCO_DEBUG_SPILL))
         fprintf(stderr, "loongvk: lane mask batch %zu (p1 probe %d)\n",
                 batch_count, lco_flag_enabled(LCO_FLAG_MASK_SAVE_P1));
      /* The p1 probe can only hold one saved mask at a time.  Process such a
       * batch one entry per outer iteration: the pass re-scans after each
       * rewrite, so the pressure scan narrows down to a single mask instead of
       * growing the slot table until the allocator fails. */
      if (lco_flag_enabled(LCO_FLAG_MASK_SAVE_P1) && batch_count > 1) {
         free(hazards);
         free(peak_batch);
         free(active);
         free(remaining);
         lco_mask_spill_lives_free(lives, live_count);
         lco_lane_spill_slots_finish(&spill_slots);
         free(spill_temps);
         program->failure = LCO_FAILURE_LANE_MASK_EXHAUSTED;
         if (error && error_size)
            snprintf(error, error_size,
                     "LCO_MASK_SAVE_P1 needs a single saved mask (batch %zu)",
                     batch_count);
         return false;
      }
      for (size_t c = 0; c < batch_count; ++c) {
         struct lco_mask_spill_live *target = batch[c];
         if (!lco_lane_spill_slots_refresh(program, &spill_slots)) {
            free(hazards);
            free(peak_batch);
            free(active);
            free(remaining);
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
            free(peak_batch);
            free(active);
            free(remaining);
            lco_mask_spill_lives_free(lives, live_count);
            lco_lane_spill_slots_finish(&spill_slots);
            free(spill_temps);
            return false;
         }
         if (lco_debug_enabled(LCO_DEBUG_SPILL))
            fprintf(stderr,
                    "loongvk:   spilled mask t%u -> sgpr t%u (uses %zu, defs %zu,"
                    " def block %zu, def opcode %s)\n",
                    target->temp, spilled, target->use_count,
                    target->def_count, target->def_block,
                    target->def_count && target->def_sites[0].instruction
                       ? lco_opcode_infos[target->def_sites[0].instruction->opcode].name
                       : "?");
         if (spilled != UINT32_MAX) {
            if (!spill_budget) {
               free(hazards);
               free(peak_batch);
               free(active);
               free(remaining);
               lco_mask_spill_lives_free(lives, live_count);
               lco_lane_spill_slots_finish(&spill_slots);
               free(spill_temps);
               if (lco_debug_enabled(LCO_DEBUG_SPILL_FAIL))
                  lco_print_program(program, stderr);
               if (error && error_size)
                  snprintf(error, error_size,
                           "lane mask spill needs more than %u saves",
                           spill_budget_limit);
               return false;
            }
            spill_budget--;
            progressed = true;
            if (spill_temp_count == spill_temp_capacity) {
               const size_t nc =
                  spill_temp_capacity ? spill_temp_capacity * 2 : 16;
               uint32_t *nt = realloc(spill_temps, nc * sizeof(*nt));
               if (!nt) {
                  free(hazards);
                  free(peak_batch);
                  free(active);
                  free(remaining);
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
      free(peak_batch);
      free(active);
      free(remaining);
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
      /* The spill introduced fresh reload masks whose definitions sit at
       * their uses; iterate until the peak fits. */
   }
   if (lco_debug_enabled(LCO_DEBUG_SPILL))
      fprintf(stderr,
              "loongvk: lane mask spill gave up after %u rounds (last peak %zu,"
              " spilled %zu masks)\n",
              rounds, last_peak, spill_temp_count);
   lco_lane_spill_slots_finish(&spill_slots);
   free(spill_temps);
   if (error && error_size)
      snprintf(error, error_size, "lane mask spill did not converge");
   return false;
}
