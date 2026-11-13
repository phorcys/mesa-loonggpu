/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_abi.h"
#include "lco_spill_slots.h"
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

/* Defined below; the reload rewrite and the entry insertion both use them. */
static struct lco_instr *
lco_ir_spill_detach_terminator(struct lco_block *block);
static bool
spill_restore_terminator(struct lco_block *block, struct lco_instr *terminator)
{
   if (!terminator || lco_block_add_instr(block, terminator))
      return true;
   free(terminator);
   return false;
}

static bool
lco_ir_spill_emit_address_from_lane(struct lco_builder *builder,
                                    struct lco_index addr,
                                    struct lco_index lane_word,
                                    unsigned base, const unsigned local[3],
                                    unsigned slot, unsigned bytes_per_lane);
static bool
lco_ir_spill_emit_address_sized(struct lco_builder *builder,
                                struct lco_index addr, unsigned base,
                                const unsigned local[3], unsigned slot,
                                unsigned bytes_per_lane);
static struct lco_instr *
lco_ir_spill_build_load_mask_byte(struct lco_builder *builder,
                                  struct lco_index destination,
                                  struct lco_index address);
static struct lco_instr *
lco_ir_spill_build_store_mask_byte(struct lco_builder *builder,
                                   struct lco_index value,
                                   struct lco_index address);
static bool
lco_ir_spill_block_reads(const struct lco_block *block, uint32_t temp);

/* Where a spilled value lives.
 *
 * Compute parks values in LDS: the region is sized by the workgroup and each
 * invocation picks its own word with the flattened local invocation id.  A
 * vertex stage has no workgroup, so its slots live in a driver-allocated
 * scratch buffer reached through a packed buffer descriptor (lco_abi.h
 * LCO_ABI_VS_SCRATCH_*): the per-invocation block holds the slots and the
 * descriptor names the buffer.  Everything above the address emission - victim
 * selection, dominance checks, reload rewriting - is the same for both. */
/* Bytes of scratch one invocation addresses.  The slot is named by the buffer
 * row's own 12-bit byte immediate (UO12 with M.offen1), so 4 KiB is both what
 * that field can name and the per-invocation stride the driver allocates. */
#define LCO_SCRATCH_SPILL_WINDOW 4096u



struct lco_spill_place {
   bool buffer;
   /* LDS: byte offset of the slot table.  Buffer: byte offset of the first slot
    * inside one invocation's scratch block. */
   unsigned base;
   unsigned bytes_per_lane;
   const unsigned *local; /* LDS only: the workgroup's three dimensions */
   /* Buffer only: the first slot this rewrite may use.  Slot numbers are
    * program-wide (lco_program.spill_prologue.next_slot) because an earlier
    * rewrite's slots stay where it put them. */
   unsigned first_slot;
   /* Buffer only: first word of the four-SGPR packed descriptor, the
    * per-instance byte stride the driver staged for this draw, and the
    * invocation's block base, i.e. vertex_id * stride_bytes + instance_id *
    * stride, computed once at the entry. */
   struct lco_index descriptor;
   struct lco_index block_base;
   /* LDS only: the invocation's byte offset inside a slot word, computed once
    * at the entry (see lco_ir_spill_insert_lane_word). */
   struct lco_index lane_word;
   bool lane_word_valid;
};

static void
lco_mark_spill_access(struct lco_instr *access, const struct lco_spill_place *place,
                      unsigned slot, unsigned victim)
{
   access->is_spill_access = true;
   access->spill_origin = victim + 1;
   if (!place->buffer) {
      const unsigned bytes = place->bytes_per_lane * place->local[0] *
                             place->local[1] * place->local[2];
      access->lds_offset = place->base + slot * bytes;
      access->lds_bytes = bytes;
   }
}

/* Where slot @slot of the scratch carrier lives: the invocation's block base
 * and the row's own byte offset.
 *
 * The address used to be rebuilt at every site - vertex_id * stride, plus
 * instance_id * instance_stride copied out of the scalar file, plus the slot -
 * which is four instructions and two live registers *at the hottest point of
 * the shader*, the very point the spill was called to relieve.  Measured on the
 * 300-value vertex fixture: every attempt parked values and the allocator's
 * demand never moved, because a store that has to build an address first costs
 * as much as the value it parks.  The offset is a field of the row, so a site
 * costs neither an instruction nor a register. */
static bool
lco_ir_spill_scratch_slot(const struct lco_spill_place *place, unsigned slot,
                          struct lco_index *address, struct lco_index *offset)
{
   if (!place->buffer)
      return false;
   const uint64_t byte = ((uint64_t)place->first_slot + slot) * 4u;
   if (byte + 4u > LCO_SCRATCH_SPILL_WINDOW)
      return false;
   *address = place->block_base;
   *offset = lco_constant((uint32_t)byte);
   return true;
}

/* An lco_index naming a temporary the spill prologue already created. */
static struct lco_index
lco_ir_spill_prologue_temp(enum lco_reg_class reg_class, uint32_t value)
{
   struct lco_index index = {0};
   index.kind = LCO_INDEX_TEMP;
   index.reg_class = reg_class;
   index.value = value;
   return index;
}

static struct lco_instr *
lco_ir_spill_build_load_mask_byte(struct lco_builder *builder,
                                  struct lco_index destination,
                                  struct lco_index address)
{
   const struct lco_index defs[] = {destination};
   const struct lco_index srcs[] = {address};
   return lco_builder_insert(builder, LCO_OPCODE_LOAD_SM_U8, 1, defs, 1,
                             srcs);
}

static struct lco_instr *
lco_ir_spill_build_store_mask_byte(struct lco_builder *builder,
                                   struct lco_index value,
                                   struct lco_index address)
{
   const struct lco_index srcs[] = {value, address};
   return lco_builder_insert(builder, LCO_OPCODE_STORE_SM_B8, 0, NULL, 2,
                             srcs);
}


/* IR spill LDS layout: ordinary values use four bytes per invocation and
 * lane-mask bits use one byte, so each slot costs local_size * bytes_per_lane.
 * Spill addresses use a 32-bit
 * immediate and the pass fails closed when the table exceeds physical LDS.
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
/* What the program asks for without any spill.  The number is the allocator's
 * floor: its peak is a lower bound on the registers the allocation needs, so
 * comparing it against the register count the shader ends up with says how much
 * the colouring costs on top of the values it has to hold (a perfect interval
 * colouring uses exactly the peak). */
static void
spill_report_no_spill(enum lco_reg_class reg_class, unsigned peak)
{
   if (!lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      return;
   fprintf(stderr, "ir-spill: no spill needed class=%u peak=%u%c",
           (unsigned)reg_class, peak, 10);
}

/* The diagnostic line the pass prints when it starts.  The forced count belongs
 * on it because it changes what the pass is trying to do: LCO_IR_SPILL_FORCE=n
 * parks n values on a program that does not need it, so its limit is the
 * program's own peak minus one rather than the register file. */
static void
spill_report_enter(const struct lco_program *program,
                   enum lco_reg_class reg_class, unsigned local_size,
                   unsigned reserve_registers, unsigned forced_count,
                   uint32_t scratch_descriptor_offset)
{
   if (!lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      return;
   fprintf(stderr,
           "ir-spill: enter blocks=%zu class=%u local=%u reserve=%u"
           " forced=%u stage=%u scratch=%u\n",
           program ? program->block_count : 0, (unsigned)reg_class, local_size,
           reserve_registers, reg_class == LCO_REG_VGPR ? forced_count : 0,
           program ? (unsigned)program->stage : 0,
           program && reg_class == LCO_REG_VGPR &&
              program->stage == MESA_SHADER_VERTEX &&
              scratch_descriptor_offset != 0);
}

static bool
lco_ir_spill_lds_layout_sized(const struct lco_program *program, unsigned slots,
                              unsigned local_size, unsigned bytes_per_lane,
                              unsigned *base, unsigned *bytes)
{
   if (slots == 0 || local_size == 0 || local_size > 1024 ||
       (bytes_per_lane != 1 && bytes_per_lane != 4))
      return false;
   const uint64_t need = (uint64_t)slots * local_size * bytes_per_lane;
   const uint64_t aligned = ((uint64_t)program->shared_size + 15u) & ~(uint64_t)15u;
   if (need == 0 || aligned + need > program->lds_limit)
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
#define LCO_IR_SPILL_MAX_SLOTS 896u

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

/* Give every window read its own assembled copy of the members it reads.
 *
 * A window read makes the allocator keep its members in adjacent registers for
 * the whole span between the definition and the read, and that pin is what keeps
 * them out of the spill: parking one member of a window would leave the reader
 * naming a register that no longer holds the other half.
 *
 * Copying the members into a fresh group right before the read moves the pin
 * onto a group that lives for two instructions, so the members themselves are
 * from then on read as individual operands - the shape the rest of the pass
 * already knows how to park, one register at a time.  The cost is the copy: one
 * p_parallelcopyN per window read (two registers held across one instruction on
 * this ISA), paid only when the program needs spilling at all.
 */
/* Temps whose definition is a copy: the allocator is expected to give each of
 * them the register of the value they copy (coalescing), so the model's live
 * count over-states the register demand by roughly this many.  Printed so the
 * over-estimate can be measured instead of argued about. */
static unsigned
spill_count_copy_definitions(const struct lco_program *program)
{
   unsigned copies = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (!info->is_value_copy && !info->is_parallel_copy &&
             !info->is_ssa_parallel_copy)
            continue;
         copies += instr->num_defs;
      }
   }
   return copies;
}

static bool
lco_ir_spill_relax_window_reads(struct lco_program *program, uint32_t at_block,
                                uint32_t at_instr, uint32_t *shift)
{
   bool changed = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         const unsigned count = info->src_group_size;
         if (count < 2 || count > instr->num_srcs)
            continue;
         struct lco_index values[LCO_MAX_PARALLEL_COPY_WIDTH];
         if (count > ARRAY_SIZE(values))
            continue;
         /* Already relaxed: the read is fed by the assembly inserted for it.
          * Without this the retry loop, which calls the spill again on the
          * program it already relaxed, would add two more registers per window
          * read every round. */
         if (i > 0) {
            const struct lco_instr *prev = block->instructions[i - 1];
            bool feeds = lco_opcode_infos[prev->opcode].is_parallel_copy &&
                         prev->num_defs >= count;
            for (unsigned k = 0; feeds && k < count; ++k)
               feeds = prev->defs[k].kind == LCO_INDEX_TEMP &&
                       instr->srcs[k].kind == LCO_INDEX_TEMP &&
                       prev->defs[k].value == instr->srcs[k].value;
            if (feeds)
               continue;
         }
         /* Only vector windows: a buffer or texture descriptor's window is a
          * scalar pair, and p_parallelcopyN is a vector pseudo (the allocator
          * has no scalar group).  Those descriptors keep their pin. */
         bool all_temps = true;
         for (unsigned k = 0; k < count; ++k) {
            values[k] = instr->srcs[k];
            if (values[k].kind != LCO_INDEX_TEMP ||
                values[k].reg_class != LCO_REG_VGPR)
               all_temps = false;
         }
         if (!all_temps)
            continue;
         struct lco_index group[LCO_MAX_PARALLEL_COPY_WIDTH];
         if (!lco_ir_spill_assemble_group(program, block, i, instr->gate, values,
                                          count, group))
            continue;
         /* Inserting may have moved the block's instruction array, so the reader
          * is looked up again instead of held across the insertion. */
         instr = block->instructions[i + 1];
         for (unsigned k = 0; k < count; ++k)
            lco_instr_set_src(instr, k, group[k]);
         changed = true;
         /* The caller's failure point names an instruction: an insertion at or
          * before it moves that instruction right by one. */
         if (shift && at_block == b && at_instr != UINT32_MAX && i <= at_instr)
            ++*shift;
         /* The assembly took index i, so the reader moved to i + 1 and the
          * loop's own increment carries past both. */
         ++i;
      }
   }
   return changed;
}

struct lco_instr *
lco_ir_spill_assemble_group(struct lco_program *program, struct lco_block *block,
                            size_t at, struct lco_index gate, const struct lco_index *values,
                            unsigned count, struct lco_index *group)
{
   if (!program || !block || !values || !group || !count ||
       count > LCO_MAX_PARALLEL_COPY_WIDTH || at > block->instruction_count)
      return NULL;
   unsigned width = count;
   enum lco_opcode opcode = count == 1 ? LCO_OPCODE_P_COPY : lco_p_parallelcopy_for_width(width);
   /* The seven-word consumer has no exact materializer. Pad to the first
    * supported window using identity slots after the requested members. */
   while (opcode == LCO_OPCODE_COUNT && width < LCO_MAX_PARALLEL_COPY_WIDTH)
      opcode = lco_p_parallelcopy_for_width(++width);
   if (opcode == LCO_OPCODE_COUNT || program->next_temp > UINT32_MAX - width)
      return NULL;
   struct lco_instr *instr = lco_instr_create(opcode);
   if (!instr)
      return NULL;
   if (!lco_block_insert_instr_at(block, at, instr)) {
      free(instr);
      return NULL;
   }
   for (unsigned k = 0; k < width; ++k) {
      const enum lco_reg_class cls = k < count ? values[k].reg_class : values[0].reg_class;
      struct lco_index def = lco_temp(program, cls);
      lco_instr_set_def(instr, k, def);
      lco_instr_set_src(instr, k, k < count ? values[k] : def);
      if (k < count)
         group[k] = def;
   }
   if (lco_instr_accepts_gate(instr))
      instr->gate = gate;
   return instr;
}

/* A data phi reads at its transfer site. Pressure rewrites which normally
 * insert a definition before a local use must put that definition before
 * the gate marker (or before the terminator on an unmarked scalar edge). */
bool
lco_insert_phi_refill(struct lco_program *program, const struct lco_cfg *cfg,
                  size_t join, struct lco_instr *phi, unsigned edge,
                  enum lco_opcode opcode, struct lco_index source)
{
   if (!lco_phi_has_inputs(phi, cfg->pred_start[join + 1] - cfg->pred_start[join])) {
      program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   struct lco_block *pred = program->blocks[cfg->preds[cfg->pred_start[join] + edge]];
   size_t at = pred->instruction_count;
   if (at && lco_opcode_infos[pred->instructions[at - 1]->opcode].is_terminator)
      --at;
   for (size_t i = at; i-- > 0;)
      if (pred->instructions[i]->opcode == LCO_OPCODE_P_PHI_GATE) {
         at = i;
         break;
      }
   const bool has_marker = at < pred->instruction_count &&
                           pred->instructions[at]->opcode == LCO_OPCODE_P_PHI_GATE;
   const struct lco_index marker_gate = has_marker
      ? pred->instructions[at]->gate : lco_predicate(0);
   struct lco_index *arg = &phi->srcs[edge];
   const struct lco_index refill = lco_temp(program, arg->reg_class);
   struct lco_builder builder = lco_builder_init(program, pred);
   builder.gate = marker_gate;
   struct lco_instr *copy =
      lco_builder_insert_at(&builder, at, opcode, 1, &refill, 1, &source);
   if (!copy) {
      program->failure = builder.error == LCO_BUILDER_OUT_OF_MEMORY ?
                         LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
      return false;
   }
   arg->value = refill.value;
   arg->value_id = 0;
   return true;
}

static bool
localize_spilled_phi_inputs(struct lco_program *program, const struct lco_cfg *cfg,
                           uint32_t victim)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *phi = block->instructions[i];
         if (!lco_opcode_infos[phi->opcode].is_phi)
            continue;
         for (unsigned s = 0; s < phi->num_srcs; ++s) {
            struct lco_index src = phi->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value != victim)
               continue;
            src.modifiers = 0;
            if (!lco_insert_phi_refill(program, cfg, b, phi, s, LCO_OPCODE_P_COPY, src))
               return false;
         }
      }
   }
   return true;
}

/* Rewrite every read of \p victim in \p block to read a fresh reload,
 * inserting the address and load before each read.  The block's terminator
 * must already be detached: the sequence is appended at the end and then moved
 * into place, and the builder refuses to append behind a terminator.  Each read
 * gets its own reload and address temporary: a single reload for all uses keeps
 * the range as long as the victim's own whenever the reads sit far apart, and
 * one shared address temporary stays live from its first use to its last and
 * cancels the register the spill just freed. */
static bool
lco_ir_spill_reload_uses(struct lco_program *program, struct lco_block *block,
                         uint32_t victim_value, size_t from,
                         const struct lco_spill_place *place, unsigned slot,
                         enum lco_reg_class reg_class,
                         struct lco_instr *terminator, unsigned *reloads,
                         struct lco_instr **last_use)
{
   struct lco_builder builder = lco_builder_init(program, block);
   builder.gate = lco_predicate(0);
   if (last_use)
      *last_use = NULL;
   size_t scan = from;
   /* The block's terminator is detached for the rewrite, because the builder
    * appends at the end and appending behind a branch would never execute.  It
    * can still be a *reader*: a nested region closes with 'czb <mask>', so for a
    * lane-mask value its only read may be that branch.  Skipping it made
    * lco_ir_spill_program_class find no read at all for every such value, report
    * 'reloads == 0' and reject the victim - which is why the lane-mask spill
    * could not park a single mask of a mask stack (mask_depth100.comp), and why
    * that shader died in the allocator with a fragmented scalar file.
    *
    * Treating the terminator as the instruction at index block->instruction_count
    * puts its reload sequence exactly where the terminator is put back: at the
    * end of the block, in front of the branch. */
   while (scan < block->instruction_count ||
          (terminator && scan == block->instruction_count)) {
      struct lco_instr *use = scan < block->instruction_count
                                 ? block->instructions[scan] : terminator;
      /* A read this pass inserted needs no reload of its own: the store's
       * source is the parked value (that store *is* the parking), and
       * rewriting it into a load of the slot it writes is a round trip that
       * frees nothing and re-parks the value for the next round.  The
       * reload's own result is a value above the watermark, so it can never
       * be a victim either. */
      if (use->is_spill_access) {
         ++scan;
         continue;
      }
      unsigned hit = UINT32_MAX;
      for (unsigned s = 0; s < use->num_srcs; ++s)
         if (use->srcs[s].kind == LCO_INDEX_TEMP &&
             use->srcs[s].value == victim_value) {
            hit = s;
            break;
         }
      const bool domain_hit =
         reg_class == LCO_REG_LANE_MASK &&
         use->gate.kind == LCO_INDEX_TEMP &&
         use->gate.reg_class == LCO_REG_LANE_MASK &&
         use->gate.value == victim_value;
      if (hit == UINT32_MAX && !domain_hit) {
         ++scan;
         continue;
      }
      const struct lco_index reload = lco_temp(program, reg_class);
      struct lco_index addr = lco_temp(program, LCO_REG_VGPR);
      struct lco_index offset = lco_constant(0);
      const struct lco_index loaded =
         reg_class == LCO_REG_LANE_MASK ? lco_temp(program, LCO_REG_VGPR)
                                        : reload;
      const size_t at = block->instruction_count;
      if (place->buffer) {
         /* The scratch carrier needs no address instruction: the slot is the
          * row's own byte offset off the invocation's block base. */
         if (!lco_ir_spill_scratch_slot(place, slot, &addr, &offset))
            return false;
         if (!lco_build_load_v_buff_b32(&builder, reload, addr,
                                        place->descriptor, offset))
            return false;
      } else if (!(place->lane_word_valid
                      ? lco_ir_spill_emit_address_from_lane(
                           &builder, addr, place->lane_word, place->base,
                           place->local, slot, place->bytes_per_lane)
                      : lco_ir_spill_emit_address_sized(
                           &builder, addr, place->base, place->local, slot,
                           place->bytes_per_lane)) ||
                 !(reg_class == LCO_REG_LANE_MASK
                      ? lco_ir_spill_build_load_mask_byte(&builder, loaded,
                                                          addr)
                      : lco_build_load_sm_b32(&builder, loaded, addr))) {
         return false;
      }
      struct lco_instr *access = block->instructions[block->instruction_count - 1];
      lco_mark_spill_access(access, place, slot, victim_value);
      if (lco_instr_accepts_gate(access) && use->gate.kind != LCO_INDEX_UNDEF)
         access->gate = use->gate;
      if (reg_class == LCO_REG_LANE_MASK &&
          !lco_build_v_cmp_lg_u32(&builder, reload, loaded,
                                  lco_constant(0)))
         return false;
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
      /* Instruction objects stay valid when the pointer array moves. */
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS2))
         fprintf(stderr, "spill-reload victim=t%u slot=%u at=%zu%c",
                 victim_value, slot, scan, 10);

      unsigned replaced = 0;
      for (unsigned s = 0; s < use->num_srcs; ++s) {
         if (use->srcs[s].kind != LCO_INDEX_TEMP ||
             use->srcs[s].value != victim_value)
            continue;
         const uint8_t source_modifiers = use->srcs[s].modifiers;
         const uint8_t source_uniformity = use->srcs[s].uniformity;
         use->srcs[s] = reload;
         use->srcs[s].modifiers = source_modifiers;
         use->srcs[s].uniformity = source_uniformity;
         ++replaced;
      }
      if (domain_hit) {
         use->gate = reload;
         ++replaced;
      }
      if (!replaced)
         return false;
      /* The read that runs last in this block: the lifetime of the parked value
       * ends there, which is what the slot table records. */
      if (last_use)
         *last_use = use;
      ++*reloads;
      scan += count + 1;
   }
   return true;
}

/* The lane id a lane-mask spill needs.
 *
 * A wave's lane-mask register is a packed 32-lane bitmap, so parking one lane's
 * bit means (mask >> lane) & 1, and every lane-mask spill starts by reading the
 * lane id:
 *
 *    v6 = v_threadid_u32
 *    v7 = v_srl_b32  p9, v6
 *    v6 = v_and_b32  v7, 0x00000001
 *
 * The value is a property of the lane, so all of those sequences compute the
 * same thing.  mask_depth200 emitted 116 of them, one per block that parks a
 * mask; round3 counted them as 6.1% of the mask-region glue (WP-02d).  Hoisting
 * them to a single definition took that shader from 3257 to 3142 instructions on
 * the same tree, paid for by the one VGPR the value now stays live in.
 *
 * Lifetime, and why the reuse is dominance-safe: the cache is one definition at
 * the head of the *entry* block, and the entry block dominates every other
 * block by construction, so a use in another block is always preceded by it -
 * no position comparison and no CFG query is involved, and nothing the spill
 * pass inserts later can move a use in front of it.
 *
 * A use inside the entry block itself does NOT reuse the cache.  That is where
 * the first version of this went wrong: spill sequences are built at the end of
 * a block and then re-inserted after the definition being spilled, so a
 * definition that looks earlier when it is found can land after the use once
 * the sequence moves (measured: use at block 0 instruction 10 against a
 * definition that finished at 16).  Inside the entry block the lane id is
 * emitted in the sequence itself, where it moves with its use - exactly what
 * the code did before the cache existed.
 *
 * Why the lane-mask clobber model does not invalidate the cached value: it is
 * an ordinary single-definition VGPR, and the clobber model is about p0-p3
 * being cleared by vector memory instructions
 * (lco_opcode_clobbers_lane_masks).  An instruction that clears a mask register
 * does not touch a VGPR, so the cached lane id lives exactly as long as its own
 * liveness says.  The other direction - does v_threadid_u32 clobber a mask? -
 * is unchanged by hoisting: it is a VOP1 with no lane_mask_clobber entry in the
 * opcode table, and it already ran between mask definitions and their uses at
 * the 116 old sites, so the entry-block placement adds no clobber position that
 * was not already there.
 *
 * Cost: one VGPR live from the entry to the last mask spill of the shader
 * (mask_depth200 stays at 8 VGPR; pressure_spill has no lane-mask spill, so its
 * count cannot move).  The lookup walks the entry block once per mask spill;
 * the entry block is a handful of instructions, and a side table keyed by
 * program would put spill state into the IR to save that scan. */
static bool
lco_spill_lane_id(struct lco_program *program, struct lco_block *block,
                  struct lco_builder *builder, struct lco_index *lane)
{
   if (!program->block_count)
      return false;
   /* blocks[0] is the entry block: the spill pass runs before layout, and the
    * rest of this file already reads it that way (lco_spill.c:847/927/1645 pick
    * program->blocks[0] as the entry; lco_entry.c:93 does too). */
   struct lco_block *entry = program->blocks[0];
   if (block != entry) {
      for (size_t i = 0; i < entry->instruction_count; ++i) {
         const struct lco_instr *instr = entry->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_THREADID_U32 ||
             instr->num_defs != 1 ||
             instr->defs[0].kind != LCO_INDEX_TEMP)
            continue;
         *lane = instr->defs[0];
         return true;
      }
      /* Materialize it at the head of the entry block.  The block being
       * rewritten is another one, so the at boundaries the sequence builders
       * captured stay valid.  The definition goes after any entry-mask capture
       * so that capture keeps its place at the front. */
      const struct lco_index fresh = lco_temp(program, LCO_REG_VGPR);
      struct lco_instr *instr = lco_instr_create(LCO_OPCODE_V_THREADID_U32);
      if (!instr || !lco_instr_set_def(instr, 0, fresh)) {
         free(instr);
         return false;
      }
      if (lco_instr_accepts_gate(instr))
         instr->gate = lco_predicate(0);
      size_t at = 0;
      for (size_t i = 0; i < entry->instruction_count; ++i)
         if (entry->instructions[i]->is_entry_capture)
            at = i + 1;
      if (!lco_block_insert_instr_at(entry, at, instr)) {
         free(instr);
         return false;
      }
      *lane = fresh;
      return true;
   }
   /* Entry block: emit in the sequence, where it moves with its use. */
   *lane = lco_temp(program, LCO_REG_VGPR);
   return lco_build_v_threadid_u32(builder, *lane) != NULL;
}

/* Emit one store for a definition of a multi-definition phi value.  The caller
 * has detached the block terminator.  All definitions use the same slot; the
 * must-defined proof in lco_ir_spill_multi_phi_safe guarantees that a reload
 * observes the store from the definition on the selected CFG path. */
static bool
lco_ir_spill_insert_phi_store(struct lco_program *program,
                              struct lco_block *block,
                              struct lco_instr *definition,
                              struct lco_index victim,
                              const struct lco_spill_place *place,
                              unsigned base, const unsigned local[3],
                              unsigned slot, unsigned bytes_per_lane,
                              enum lco_reg_class reg_class)
{
   struct lco_builder builder = lco_builder_init(program, block);
   builder.gate = lco_predicate(0);
   const struct lco_index address = lco_temp(program, LCO_REG_VGPR);
   struct lco_index value = victim;
   const size_t at = block->instruction_count;
   bool built = true;
   if (reg_class == LCO_REG_LANE_MASK) {
      struct lco_index xlane;
      const struct lco_index shifted = lco_temp(program, LCO_REG_VGPR);
      value = lco_temp(program, LCO_REG_VGPR);
      built = lco_spill_lane_id(program, block, &builder, &xlane) &&
              lco_build_v_srl_b32(&builder, shifted, victim, xlane) &&
              lco_build_v_and_b32(&builder, value, shifted,
                                  lco_constant(1));
   }
   built = built &&
           (place->lane_word_valid
               ? lco_ir_spill_emit_address_from_lane(
                    &builder, address, place->lane_word, base, local, slot,
                    bytes_per_lane)
               : lco_ir_spill_emit_address_sized(
                    &builder, address, base, local, slot, bytes_per_lane));
   built = built &&
           (reg_class == LCO_REG_LANE_MASK
               ? lco_ir_spill_build_store_mask_byte(&builder, value, address)
               : lco_build_store_sm_b32(&builder, value, address));
   if (!built)
      return false;

   struct lco_instr *access = block->instructions[block->instruction_count - 1];
   lco_mark_spill_access(access, place, slot, victim.value);
   if (lco_instr_accepts_gate(access) && definition->gate.kind != LCO_INDEX_UNDEF)
      access->gate = definition->gate;
   const size_t count = block->instruction_count - at;
   struct lco_instr *sequence[12];
   if (count > ARRAY_SIZE(sequence))
      return false;
   for (size_t i = 0; i < count; ++i)
      sequence[i] = block->instructions[at + i];
   block->instruction_count = at;

   size_t definition_at = SIZE_MAX;
   for (size_t i = 0; i < block->instruction_count; ++i)
      if (block->instructions[i] == definition) {
         definition_at = i;
         break;
      }
   if (definition_at == SIZE_MAX)
      return false;
   for (size_t i = 0; i < count; ++i)
      if (!lco_block_insert_instr_at(block, definition_at + 1 + i,
                                     sequence[i]))
         return false;

   return true;
}

/* Rewrite and save a value whose definitions are all phi copies.  Stores are
 * emitted after every definition, while each read gets the normal per-use
 * reload sequence. */
static bool
lco_ir_spill_multi_phi(struct lco_program *program, uint32_t victim_value,
                       const struct lco_spill_place *place, unsigned base,
                       const unsigned local[3], unsigned slot,
                       unsigned bytes_per_lane, unsigned *reloads)
{
   *reloads = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      /* Ask before detaching: the terminator can be the only reader. */
      const bool reads = lco_ir_spill_block_reads(block, victim_value);
      struct lco_instr *terminator = lco_ir_spill_detach_terminator(block);
      if (reads &&
          !lco_ir_spill_reload_uses(program, block, victim_value, 0, place,
                                    slot, LCO_REG_VGPR, terminator, reloads,
                                    NULL)) {
         if (terminator)
            (void)spill_restore_terminator(block, terminator);
         return false;
      }
      if (!spill_restore_terminator(block, terminator))
         return false;
   }

   if (!*reloads)
      return true;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      struct lco_instr *terminator = lco_ir_spill_detach_terminator(block);
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         bool defines = false;
         for (unsigned d = 0; d < instr->num_defs; ++d)
            defines |= instr->defs[d].kind == LCO_INDEX_TEMP &&
                       instr->defs[d].value == victim_value;
         if (!defines)
            continue;
         struct lco_index source = {0};
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value == victim_value)
               source = instr->defs[d];
         if (!lco_ir_spill_insert_phi_store(
                program, block, instr, source, place, base, local, slot,
                bytes_per_lane, LCO_REG_VGPR)) {
            if (terminator)
               (void)spill_restore_terminator(block, terminator);
            return false;
         }
         ++i;
      }
      if (!spill_restore_terminator(block, terminator))
         return false;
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
         (void)spill_restore_terminator(entry, terminator);
      return false;
   }
   for (size_t k = 0; k < count; ++k)
      seq[k] = entry->instructions[at + k];
   entry->instruction_count = at;
   bool ok = true;
   for (size_t k = 0; k < count && ok; ++k)
      ok = lco_block_insert_instr_at(entry, position + k, seq[k]);
   if (ok && terminator)
      ok = spill_restore_terminator(entry, terminator);
   return ok;
}

/* The VOP3 source operand for one workgroup dimension in a lane-word mad.
 *
 * v_mad_u32 is a VOP3 row, so each source slot is either a register or an
 * inline constant (lco_pack_vop_selector -> lco_vop_constant_selector: 0..64,
 * -1..-16 and eleven special values).  A workgroup dimension above 64 has no
 * inline encoding and the packer then rejects the whole shader with "v_mad_u32
 * requires an 8-bit VGPR destination and three VOP sources" - measured on
 * local_size=(128,2) with a forced spill (review SPILL-001 / P0 WP-04).
 * Materialising the dimension once with v_mov_imm_b32 fixes that: the
 * vop_imm_b32 row carries the full 32-bit IJ32 immediate, so it always encodes.
 * A dimension that does encode stays inline, which is every 2D/3D shape in the
 * corpus (local_size_x <= 64) and costs neither an instruction nor a register.
 *
 * The materialised temporary is created above the spill watermark, so no
 * rewrite can pick it as a victim, and it lives only for the mad it feeds. */
static bool
lco_ir_spill_lane_source(struct lco_builder *builder, unsigned value,
                         struct lco_index *source)
{
   if (lco_vop_constant_selector(value, NULL)) {
      *source = lco_constant(value);
      return true;
   }
   const struct lco_index temp = lco_temp(builder->program, LCO_REG_VGPR);
   if (temp.kind != LCO_INDEX_TEMP ||
       !lco_build_v_mov_imm_b32(builder, temp, lco_constant(value)))
      return false;
   *source = temp;
   return true;
}

/* The invocation's byte offset inside one slot, computed once at the entry:
 *
 *   lane_word = (v0 + local_x * (v1 + local_y * v2)) * bytes_per_lane
 *
 * Every store and reload then needs a single immediate add instead of
 * rebuilding the whole chain, which a spilling shader pays per site.  Only the
 * LDS carrier uses it: the scratch carrier's address scales the
 * vertex id by the compiled stride and is short enough to leave alone.
 *
 * The sequence is at most six instructions (mov, [mov,] mad, [mov,] mad, sll),
 * inside the eight slots lco_ir_spill_dock_entry_sequence moves. */
static bool
lco_ir_spill_insert_lane_word(struct lco_program *program,
                              struct lco_index *lane_word,
                              unsigned bytes_per_lane, char *error,
                              size_t error_size)
{
   struct lco_spill_prologue *prologue = &program->spill_prologue;
   if (prologue->lane_valid && prologue->lane_bytes == bytes_per_lane) {
      /* Established by an earlier rewrite of this program: it is the same
       * expression, so emitting it again would only add a register per
       * attempt (see lco_ir_spill_prepare_scratch). */
      *lane_word = lco_ir_spill_prologue_temp(LCO_REG_VGPR, prologue->lane_word);
      return true;
   }
   struct lco_block *entry = program->blocks[0];
   struct lco_instr *terminator = lco_ir_spill_detach_terminator(entry);
   const size_t at = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   builder.gate = lco_predicate(0);
   *lane_word = lco_temp(program, LCO_REG_VGPR);
   const unsigned local_x = program->local_size[0] ? program->local_size[0] : 1u;
   const unsigned local_y = program->local_size[1] ? program->local_size[1] : 1u;
   const unsigned local_z = program->local_size[2] ? program->local_size[2] : 1u;
   bool built =
      lco_build_v_mov_b32(&builder, *lane_word, lco_fixed(LCO_REG_VGPR, 0));
   if (built && (local_y > 1 || local_z > 1)) {
      struct lco_index source;
      built = lco_ir_spill_lane_source(&builder, local_x, &source) &&
              lco_build_v_mad_u32(&builder, *lane_word,
                                  lco_fixed(LCO_REG_VGPR, 1), source,
                                  *lane_word);
   }
   if (built && local_z > 1) {
      struct lco_index source;
      built = lco_ir_spill_lane_source(&builder, local_x * local_y, &source) &&
              lco_build_v_mad_u32(&builder, *lane_word,
                                  lco_fixed(LCO_REG_VGPR, 2), source,
                                  *lane_word);
   }
   if (built && bytes_per_lane == 4)
      built = lco_build_v_sll_b32(&builder, *lane_word, *lane_word,
                                  lco_constant(2));
   else if (bytes_per_lane != 1)
      built = false;
   if (!built)
      free(terminator);
   if (!built || !lco_ir_spill_dock_entry_sequence(program, terminator, at)) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   prologue->lane_word = lane_word->value;
   prologue->lane_bytes = bytes_per_lane;
   prologue->lane_valid = true;
   return true;
}

/* Address of spill slot @slot from the precomputed lane word: one immediate
 * add.  Returns false when the offset leaves physical LDS. */
static bool
lco_ir_spill_emit_address_from_lane(struct lco_builder *builder,
                                    struct lco_index addr,
                                    struct lco_index lane_word,
                                    unsigned base, const unsigned local[3],
                                    unsigned slot, unsigned bytes_per_lane)
{
   const unsigned local_x = local[0] ? local[0] : 1u;
   const unsigned local_y = local[1] ? local[1] : 1u;
   const unsigned local_z = local[2] ? local[2] : 1u;
   const uint64_t stride = (uint64_t)local_x * local_y * local_z *
                           bytes_per_lane;
   const uint64_t offset = base + (uint64_t)slot * stride;
   if ((bytes_per_lane != 1 && bytes_per_lane != 4) ||
       offset >= LCO_ABI_COMPUTE_LDS_BYTES)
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
      /* A store this pass inserted is the parking itself, not a read that
       * needs a reload.  Counting it made an already-parked value look
       * readable for ever: every retry round re-parked the same phi values
       * and rewrote each one into load(slot) / store(slot) - a round trip
       * that frees no register, spends a slot, and left the model peak
       * frozen while the allocator stayed one register short (measured on
       * matmul_q8_0_q8_1_s: reloads=2 per victim, which were its own two
       * stores, 5 slots and 640 bytes of LDS per round, peak 384 unchanged
       * over fifteen rounds).  A value whose reads are all spill accesses
       * has nothing left to reload, which is exactly what the dockable set
       * needs to know. */
      if (instr->is_spill_access)
         continue;
      if (instr->gate.kind == LCO_INDEX_TEMP &&
          instr->gate.value == temp)
         return true;
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
             instr->srcs[s].value == temp)
            return true;
   }
   return false;
}

/* A value with more than one definition can share one spill slot when every
 * read of it is *must-defined*: on every path to the read one of the
 * definitions has already executed, so the slot holds this value rather than
 * another invocation's or a previous iteration's.
 *
 * That data-flow fact is the whole requirement.  It used to be paired with
 * "every definition is a de-SSA phi copy", which is a property of how the value
 * came to have several definitions and not of the rewrite: the rewrite stores
 * behind *every* definition and reloads at *every* read, so each reload reads a
 * store that is on its own path, whatever instruction the definition happens to
 * be.  The pairing cost matmul_q8_0_q8_1_s every one of its live values - its
 * accumulators are rewritten by ordinary arithmetic inside the loop body, so
 * the phi-copy test rejected all 172 of them and the allocator held 250
 * registers it could not park (LCO_IR_SPILL_STATS, point 95/16).
 *
 * Returns 0 when the value can be parked, or a LCO_SPILL_DOCK_* reason so the
 * statistics can name what is left. */
static unsigned
lco_ir_spill_multi_def_reason(const struct lco_program *program,
                              const struct lco_cfg *cfg, uint32_t temp)
{
   if (!program || !cfg || !cfg->resolvable || temp >= program->next_temp)
      return LCO_SPILL_DOCK_MULTI_OTHER;

   unsigned defs = 0;
   bool has_use = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value != temp)
               continue;
            ++defs;
         }
         /* Only a read the shader wrote counts.  A store this pass
          * inserted reads the value too, and treating it as a use kept a
          * fully parked phi value in the dockable set for ever: every round
          * offered it again, the rewrite turned its store into load plus
          * store, and the batch reported a parked value that freed nothing. */
         if (instr->is_spill_access)
            continue;
         if (instr->gate.kind == LCO_INDEX_TEMP &&
             instr->gate.value == temp)
            has_use = true;
         for (unsigned s = 0; s < instr->num_srcs; ++s)
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value == temp)
               has_use = true;
      }
   }
   if (defs < 2)
      return LCO_SPILL_DOCK_MULTI_FEW_DEFS;
   if (!has_use)
      return LCO_SPILL_DOCK_MULTI_NO_USE;

   const size_t blocks = program->block_count;
   bool *in = calloc(blocks ? blocks : 1, sizeof(*in));
   bool *out = calloc(blocks ? blocks : 1, sizeof(*out));
   bool *next_in = calloc(blocks ? blocks : 1, sizeof(*next_in));
   bool *next_out = calloc(blocks ? blocks : 1, sizeof(*next_out));
   if (!in || !out || !next_in || !next_out) {
      free(in);
      free(out);
      free(next_in);
      free(next_out);
      return LCO_SPILL_DOCK_MULTI_OTHER;
   }

   /* Must-defined is a *forward must* data-flow fact, so it is solved for the
    * greatest fixed point: every block starts defined and the iteration only
    * ever removes what a path can reach without a definition.
    *
    * The least fixed point - everything starts undefined - is the wrong
    * answer for a loop.  A value defined before the loop and redefined at its
    * latch is defined at the top of the body on every iteration: the first
    * one through the pre-loop store, every later one through the latch store
    * of the previous iteration.  Starting from undefined called that shape
    * undefined and refused 154 of the loop-carried values in
    * matmul_q8_0_q8_1_s - which is exactly the pinned set the allocator was
    * short of (LCO_IR_SPILL_STATS: pinned-dead=97 of 175 held at 95/16, and
    * 249 of 252 slots in use with a single register missing).
    *
    * The shape that must stay refused still is: the loop can be entered from
    * a path where nothing defines the value.  There the entry edge is false,
    * so the header is false and the whole cycle collapses to false - which is
    * the first iteration reading a slot no store has written. */
   memset(in, 1, (blocks ? blocks : 1) * sizeof(*in));
   memset(out, 1, (blocks ? blocks : 1) * sizeof(*out));
   for (size_t iteration = 0; iteration <= blocks + 1; ++iteration) {
      bool changed = false;
      for (size_t b = 0; b < blocks; ++b) {
         bool state = false;
         if (b != 0 && cfg->pred_start && cfg->preds) {
            const size_t first = cfg->pred_start[b];
            const size_t last = cfg->pred_start[b + 1];
            state = first != last;
            for (size_t p = first; p < last; ++p) {
               const uint32_t pred = cfg->preds[p];
               if (pred >= blocks || !out[pred]) {
                  state = false;
                  break;
               }
            }
         }
         next_in[b] = state;
         for (size_t i = 0; i < program->blocks[b]->instruction_count; ++i) {
            const struct lco_instr *instr = program->blocks[b]->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == temp)
                  state = true;
         }
         next_out[b] = state;
         if (next_in[b] != in[b] || next_out[b] != out[b])
            changed = true;
      }
      memcpy(in, next_in, blocks * sizeof(*in));
      memcpy(out, next_out, blocks * sizeof(*out));
      if (!changed)
         break;
   }

   bool safe = true;
   uint32_t unsafe_block = UINT32_MAX, unsafe_instr = UINT32_MAX;
   for (size_t b = 0; b < blocks && safe; ++b) {
      bool state = in[b];
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         /* A spill access reads nothing the shader asked for: the store is
          * the parking and the load comes from a slot.  Counting them made
          * the must-defined proof refuse values whose only remaining reader
          * was the store of an earlier round. */
         bool reads = !instr->is_spill_access &&
                      instr->gate.kind == LCO_INDEX_TEMP &&
                      instr->gate.value == temp;
         for (unsigned s = 0; !instr->is_spill_access && s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind != LCO_INDEX_TEMP || instr->srcs[s].value != temp)
               continue;
            if (lco_opcode_infos[instr->opcode].is_phi) {
               if (!lco_phi_has_inputs(instr, cfg->pred_start[b + 1] - cfg->pred_start[b]) ||
                   !out[cfg->preds[cfg->pred_start[b] + s]])
                  safe = false;
            } else {
               reads = true;
            }
         }
         if (!safe || (reads && !state)) {
            safe = false;
            unsafe_block = (uint32_t)b;
            unsafe_instr = (uint32_t)i;
            break;
         }
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value == temp)
               state = true;
      }
   }

   /* LCO_IR_SPILL_STATS3 names the value and walks the predecessor chain 
    * that the must-defined proof refuses.  It has to run before the state 
    * arrays are freed: reading them afterwards is a use-after-free and 
    * reported "191" as a boolean. */
   if (!safe && lco_flag_value(LCO_FLAG_IR_SPILL_STATS3) && cfg->pred_start &&
       cfg->preds) {
      fprintf(stderr,
              "ir-spill: not-must-defined t%u defs=%u read=%u/%u ",
              temp, defs, unsafe_block, unsafe_instr);
      uint32_t level = unsafe_block;
      for (unsigned depth = 0; depth < 3 && level < blocks; ++depth) {
         fprintf(stderr, "<-%u[%d]{", level,
                 level == 0 ? 0 : (int)out[level]);
         const size_t first = cfg->pred_start[level];
         const size_t last = cfg->pred_start[level + 1];
         uint32_t next_level = UINT32_MAX;
         for (size_t e = first; e < last; ++e) {
            const uint32_t pred = cfg->preds[e];
            fprintf(stderr, "%u:%d ", pred,
                    pred < blocks ? (int)out[pred] : -1);
            if (pred < blocks && !out[pred] && next_level == UINT32_MAX)
               next_level = pred;
         }
         fprintf(stderr, "} ");
         level = next_level;
      }
      fprintf(stderr, "%c", 10);
   }

   free(in);
   free(out);
   free(next_in);
   free(next_out);
   return safe ? 0u : (unsigned)LCO_SPILL_DOCK_MULTI_NOT_MUST_DEFINED;
}


/* The colouring's invariants, checked rather than assumed.  One call can only
 * park a value into a slot that is already there or into a fresh one, so it
 * never issues more slots than it parks; and a call that parks anything must
 * have a table to show for it.  The second half is the state the review found in
 * round 10 - a table nobody wrote to while the pass reported parked values - and
 * it fails closed on purpose: a shader that reads another value's slot is worse
 * than one that does not compile. */
static bool
lco_ir_spill_check_slots(const struct lco_spill_prologue *prologue,
                         unsigned slot_before, unsigned spilled, char *error,
                         size_t error_size)
{
   if (!spilled)
      return true;
   if (prologue->slot_count < slot_before ||
       prologue->slot_count - slot_before > spilled ||
       prologue->slot_count == 0) {
      if (error && error_size)
         snprintf(error, error_size,
                  "spill slot table is inconsistent: %u parked values issued %u"
                  " new slots (table %u -> %u)",
                  spilled,
                  prologue->slot_count >= slot_before
                     ? prologue->slot_count - slot_before
                     : 0u,
                  slot_before, prologue->slot_count);
      return false;
   }
   return true;
}

/* The region this call parked into: grow the window to cover it and keep the
 * class's record in step, so the next attempt grows this region in place instead
 * of laying a second one out behind it (which would move every slot and reset
 * the table). */
static bool
lco_ir_spill_grow_region(struct lco_program *program,
                         struct lco_spill_prologue *prologue,
                         enum lco_reg_class reg_class, unsigned base,
                         unsigned per_slot)
{
   const uint64_t region_end =
      (uint64_t)base + (uint64_t)prologue->slot_count * per_slot;
   if (region_end > program->lds_limit) {
      program->failure = LCO_FAILURE_SPILL_LDS_CAPACITY;
      return false;
   }
   if (region_end > program->shared_size)
      program->shared_size = (uint32_t)region_end;
   const unsigned index = (unsigned)reg_class;
   if (index < LCO_REG_CLASS_COUNT && prologue->lds_region_valid[index]) {
      if (prologue->lds_slots[index] < prologue->slot_count)
         prologue->lds_slots[index] = prologue->slot_count;
      prologue->lds_bytes[index] = (unsigned)(region_end - base);
   }
   program->uses_shared = true;
   return true;
}

/* The values this pass can actually park, decided once.
 *
 * A victim needs a dominated use it can reload. The use and definition
 * relationships hold before the first store is inserted, because this pass only
 * adds temporaries above the watermark and rewrites reads into reloads, so one
 * scan decides them here and the picker never chooses outside the set.  The
 * per-victim checks stay as a safety net, so a rejection does not rebuild
 * liveness for every retry. */
uint8_t *
lco_ir_spill_dockable_set(const struct lco_program *program,
                          enum lco_reg_class reg_class, uint32_t spare_from,
                          struct lco_cfg *cfg,
                          const struct lco_live_ranges *ranges,
                          uint8_t **reasons_out, char *error,
                          size_t error_size)
{
   const size_t blocks = program->block_count;
   const size_t temps = spare_from ? spare_from : 1u;
   uint8_t *dockable = calloc(temps, 1);
   /* Why a value is missing from the set, for the statistics: the caller can
    * report how much of the held set the proof refuses and for which reason. */
   uint8_t *reasons = calloc(temps, 1);
   uint8_t *readers = calloc(temps * (blocks ? blocks : 1u), 1);
   /* The CFG and the live ranges come from the caller: it needs both again for
    * the first selection of the retry loop, and building them twice per spill
    * call was most of what was left of the ir-spill time (WP-19 S2a). */
   bool ok = dockable && reasons && readers;
   if (ok) {
      for (size_t b = 0; b < blocks; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            /* A store this pass inserted is not a reader: it is the
             * parking itself.  Counting it made an already-parked value
             * look parkable, so every round proposed the same sixteen
             * values, the rewrite refused all sixteen with "no reads", and
             * the batch spent its attempts on them (843 refusals of that
             * one kind on matmul_q8_0_q8_1_s). */
            if (instr->is_spill_access)
               continue;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_TEMP && src.value < spare_from) {
                  size_t owner = b;
                  if (lco_opcode_infos[instr->opcode].is_phi) {
                     if (!lco_phi_has_inputs(instr, cfg->pred_start[b + 1] - cfg->pred_start[b])) {
                        ok = false;
                        break;
                     }
                     owner = cfg->preds[cfg->pred_start[b] + s];
                  }
                  readers[(size_t)src.value * blocks + owner] = 1;
               }
            }
            const struct lco_index domain = instr->gate;
            if (domain.kind == LCO_INDEX_TEMP && domain.value < spare_from)
               readers[(size_t)domain.value * blocks + b] = 1;
         }
      }
   }
   /* LCO_IR_SPILL_STATS3: the predecessor graph the must-defined proof walks,
    * once per call.  Reading the proof's verdict without the graph it walked
    * cannot tell a shader with no legal spill from a broken proof. */
   if (ok && lco_flag_value(LCO_FLAG_IR_SPILL_STATS3)) {
      fprintf(stderr, "ir-spill: cfg blocks=%zu%c", blocks, 10);
      for (size_t b = 0; b < blocks; ++b) {
         fprintf(stderr, "ir-spill: cfg %zu=", b);
         for (size_t e = cfg->pred_start[b]; e < cfg->pred_start[b + 1]; ++e)
            fprintf(stderr, "%u ", cfg->preds[e]);
         fprintf(stderr, "%c", 10);
      }
   }
   unsigned refused_multi = 0, refused_dom = 0, refused_wrap = 0;
   unsigned refused_read = 0;
   for (uint32_t t = 0; ok && t < spare_from; ++t) {
      if (ranges->count[t] != 1) {
         /* The multi-definition form stores every definition, so it only pays
          * off on the LDS carrier, where the alternative is no rescue at all.
          * On the scratch carrier it is also what let a program with no
          * remaining single-definition victim keep spilling until the slot
          * table was full: the peak never moved because the extra stores sit
          * after the pressure point.  Keep it LDS-only until its must-defined
          * proof has a regression of its own. */
         if (reg_class == LCO_REG_VGPR &&
             program->stage == MESA_SHADER_COMPUTE && ranges->count[t] > 1 &&
             ranges->ranges[ranges->start[t]].reg_class == reg_class) {
            const unsigned reason =
               lco_ir_spill_multi_def_reason(program, cfg, t);
            if (!reason) {
               dockable[t] = 1;
            } else {
               reasons[t] = (uint8_t)reason;
               ++refused_multi;
            }
         } else if (ranges->count[t] > 1) {
            reasons[t] = LCO_SPILL_DOCK_MULTI_OTHER;
            ++refused_multi;
         }
         continue;
      }
      const struct lco_live_range *range = &ranges->ranges[ranges->start[t]];
      /* A wrapped range is decided by the dominance test below, not refused
       * here: "the definition dominates every reader" is the property the
       * rewrite needs, and it is exactly what a loop-carried value whose
       * definition sits in a block every path reaches satisfies. */
      if (range->reg_class != reg_class)
         continue;
      const uint32_t def_block = range->def_block;
      const size_t def_at = range->def_instr;
      if (def_block >= blocks || def_at >= program->blocks[def_block]->instruction_count) {
         reasons[t] = LCO_SPILL_DOCK_NOT_DOMINATED;
         continue;
      }
      const struct lco_block *block = program->blocks[def_block];
      bool dominated = true;
      bool has_read = false;
      for (size_t b = 0; b < blocks && dominated; ++b) {
         if (!readers[(size_t)t * blocks + b])
            continue;
         has_read = true;
         if (b != def_block)
            dominated = lco_cfg_dominates(cfg, def_block, b);
      }
      if (!dominated || !has_read) {
         ++refused_dom;
         continue;
      }
      /* A read *inside* the defining block, before the definition, is only
       * sound when every path into that block passes the definition: the value
       * then comes from the previous iteration, exactly like the register.  If a
       * predecessor can be reached without it - the classic "loop body entered
       * from its header" - the first iteration would read a slot nothing has
       * written yet, which is a different program even though both read
       * garbage. */
      if (range->wraps) {
         bool early_read = false;
         for (size_t i = 0; i < def_at && !early_read; ++i) {
            const struct lco_instr *scan = block->instructions[i];
            if (scan->gate.kind == LCO_INDEX_TEMP &&
                scan->gate.value == t)
               early_read = true;
            for (unsigned s = 0; !lco_opcode_infos[scan->opcode].is_phi && s < scan->num_srcs; ++s)
               early_read |= scan->srcs[s].kind == LCO_INDEX_TEMP &&
                             scan->srcs[s].value == t;
         }
         if (early_read) {
            bool entered_through_def = true;
            for (size_t e = cfg->pred_start[def_block];
                 e < cfg->pred_start[def_block + 1] && entered_through_def; ++e) {
               const uint32_t pred = cfg->preds[e];
               if (pred == def_block)
                  continue;
               entered_through_def = lco_cfg_dominates(cfg, def_block, pred);
            }
            if (!entered_through_def) {
               ++refused_wrap;
               continue;
            }
         }
      }
      dockable[t] = 1;
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS)) {
      unsigned docked = 0;
      if (ok)
         for (uint32_t t = 0; t < spare_from; ++t)
            docked += dockable[t] ? 1u : 0u;
      fprintf(stderr,
              "ir-spill: dockable class=%u total=%u docked=%u multi-refused=%u "
              "dom-refused=%u wrap-refused=%u%c",
              (unsigned)reg_class, spare_from, docked, refused_multi,
              refused_dom, refused_wrap, 10);
      unsigned blocked[LCO_SPILL_DOCK_LANE_DOMAIN + 1] = {0};
      if (ok)
         for (uint32_t t = 0; t < spare_from; ++t)
            if (reasons[t] && reasons[t] < ARRAY_SIZE(blocked))
               ++blocked[reasons[t]];
      fprintf(stderr,
              "ir-spill: dockable-blocked not-must-defined=%u no-use=%u "
              "few-defs=%u other=%u not-dominated=%u wrap-entry=%u "
              "lane-domain=%u%c",
              blocked[LCO_SPILL_DOCK_MULTI_NOT_MUST_DEFINED],
              blocked[LCO_SPILL_DOCK_MULTI_NO_USE],
              blocked[LCO_SPILL_DOCK_MULTI_FEW_DEFS],
              blocked[LCO_SPILL_DOCK_MULTI_OTHER],
              blocked[LCO_SPILL_DOCK_NOT_DOMINATED],
              blocked[LCO_SPILL_DOCK_WRAP_ENTRY],
              blocked[LCO_SPILL_DOCK_LANE_DOMAIN], 10);
   }
   (void)refused_read;
   free(readers);
   if (!ok) {
      free(dockable);
      free(reasons);
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return NULL;
   }
   if (reasons_out)
      *reasons_out = reasons;
   else
      free(reasons);
   return dockable;
}

/* Establish the scratch carrier's invariant setup, once for the program.
 *
 * The window load and the invocation's block base are the same for every
 * rewrite of one program, so the first one emits them and the rest reuse them:
 * the post-RA retry runs the rewrite up to 24 times on the same program, and a
 * per-call setup charges the shader four scalar registers and one vector
 * register *per attempt*.  Measured on the 300-value vertex fixture before this
 * existed: eleven attempts left 22 descriptor loads (88 live SGPRs) at the
 * entry, and the compile died of scalar exhaustion while rescuing a
 * vector-pressure shader.
 *
 * The per-invocation stride is frozen here too.  Every address this carrier
 * emits is relative to the block base, so growing the stride on a later attempt
 * would move the slots the earlier one already stored into; a later attempt
 * that needs more slots than the frozen stride holds reports it instead.
 */
static bool
lco_ir_spill_prepare_scratch(struct lco_program *program,
                             uint32_t descriptor_offset, unsigned slots,
                             struct lco_spill_place *place, char *error,
                             size_t error_size)
{
   struct lco_spill_prologue *prologue = &program->spill_prologue;
   place->buffer = true;
   place->base = 0;
   if (prologue->descriptor != 0) {
      if (prologue->descriptor_offset != descriptor_offset)
         return false;
      if (prologue->next_slot >= prologue->stride_bytes / 4u)
         return false;
      place->descriptor =
         lco_ir_spill_prologue_temp(LCO_REG_SGPR, prologue->descriptor);
      place->block_base =
         lco_ir_spill_prologue_temp(LCO_REG_VGPR, prologue->block_base);
      place->first_slot = prologue->next_slot;
      program->scratch_size = prologue->stride_bytes;
      return true;
   }
   if (descriptor_offset == 0)
      return false;
   /* First rewrite: the plan's slot count, rounded up to a power of two and
    * never past the window the offset field can name. */
   unsigned stride_bytes = 64u;
   /* Twice the plan plus the transients a store and its reloads add: the retry
    * loop walks up to the plan's own number of slots, and a window that only
    * covers the first attempt leaves the second one nowhere to park. */
   const uint64_t want = ((uint64_t)slots * 2u + 8u) * 4u;
   while ((uint64_t)stride_bytes < want &&
          stride_bytes < LCO_SCRATCH_SPILL_WINDOW)
      stride_bytes *= 2u;
   if (stride_bytes > LCO_SCRATCH_SPILL_WINDOW)
      stride_bytes = LCO_SCRATCH_SPILL_WINDOW;
   struct lco_block *entry = program->blocks[0];
   struct lco_instr *terminator = lco_ir_spill_detach_terminator(entry);
   const size_t at = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   builder.gate = lco_predicate(0);
   struct lco_index descriptor[4], staged[4];
   for (unsigned i = 0; i < 4; ++i) {
      descriptor[i] = lco_temp(program, LCO_REG_SGPR);
      staged[i] = lco_temp(program, LCO_REG_SGPR);
   }
   const struct lco_index block_base = lco_temp(program, LCO_REG_VGPR);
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
      /* block_base = vertex_id * stride_bytes + instance_id * stride.  Both
       * terms are loop invariant, so the block base is one vector register for
       * the whole shader and every slot is an immediate off it.  The strides
       * come straight from the scalar file: a vop source names any register
       * file, so the copy the per-site chain used to make was never needed. */
      lco_build_v_mul_imm_u32(&builder, block_base, lco_fixed(LCO_REG_VGPR, 0),
                              lco_constant(stride_bytes)) &&
      lco_build_v_mad_u32(&builder, block_base, lco_fixed(LCO_REG_VGPR, 1),
                          staged[0], block_base);
   if (!built) {
      if (terminator)
         (void)spill_restore_terminator(entry, terminator);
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
         (void)spill_restore_terminator(entry, terminator);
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
      ok = spill_restore_terminator(entry, terminator);
   if (!ok) {
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   prologue->descriptor = descriptor[0].value;
   prologue->block_base = block_base.value;
   prologue->descriptor_offset = descriptor_offset;
   prologue->stride_bytes = stride_bytes;
   prologue->next_slot = 0;
   program->scratch_size = stride_bytes;
   place->descriptor = descriptor[0];
   place->block_base = block_base;
   place->first_slot = 0;
   return true;
}

/* The LDS spill carrier lays out one element per local invocation. Read the
 * displacement and lane base from the address instruction before RA. */
struct lco_spill_range {
   uint32_t base_temp, start, end;
};

static bool
lco_spill_range(const struct lco_block *block, size_t at, unsigned width,
                unsigned invocations, struct lco_spill_range *range)
{
   const struct lco_instr *access = block->instructions[at];
   if (!access->num_srcs || !access->spill_origin)
      return false;
   const struct lco_index addr = access->srcs[access->num_srcs - 1];
   if (addr.kind != LCO_INDEX_TEMP || addr.reg_class != LCO_REG_VGPR ||
       addr.modifiers)
      return false;
   for (size_t j = at; j-- > 0;) {
      const struct lco_instr *def = block->instructions[j];
      /* Spill addresses and accesses use the same logical p0 before RA.
       * Physical mask preservation across memory is handled after RA. */
      if (lco_instr_predicate_writes(def) & 1)
         return false;
      for (unsigned d = 0; d < def->num_defs; ++d) {
         if (def->defs[d].kind != LCO_INDEX_TEMP || def->defs[d].value != addr.value)
            continue;
         if (def->opcode != LCO_OPCODE_V_ADD_IMM_U32 || def->num_srcs != 2 ||
             lco_gate_selector(def) ||
             def->srcs[0].kind != LCO_INDEX_TEMP || def->srcs[0].reg_class != LCO_REG_VGPR ||
             def->srcs[0].modifiers || def->srcs[1].kind != LCO_INDEX_CONSTANT)
            return false;
         const uint32_t start = def->srcs[1].value;
         const uint64_t end = start + (uint64_t)width * invocations;
         if (!invocations || end > LCO_ABI_COMPUTE_LDS_BYTES)
            return false;
         *range = (struct lco_spill_range){def->srcs[0].value, start, end};
         return true;
      }
   }
   return false;
}

/* Each path to the reload must encounter its victim as the last writer.
 * Revisit the full reload block on a backedge, even after scanning the
 * prefix of that block. A reachable cycle also has an incoming entry path. */
static enum lco_status
lco_check_lds_reload(const struct lco_program *program, const struct lco_cfg *cfg,
                     uint32_t reload_block, size_t reload_at, unsigned invocations,
                     bool *seen, uint32_t *pending, bool *crosses_p0_write,
                     char *error, size_t size)
{
   const struct lco_block *block = program->blocks[reload_block];
   const struct lco_instr *load = block->instructions[reload_at];
   const unsigned width = load->opcode == LCO_OPCODE_LOAD_SM_B32 ? 4 : 1;
   struct lco_spill_range want;
   if (!lco_spill_range(block, reload_at, width, invocations, &want)) {
      if (error && size)
         snprintf(error, size, "unrecognized LDS reload at bb%u instruction %zu",
                  reload_block, reload_at);
      return LCO_ERROR_UNSUPPORTED;
   }

   memset(seen, 0, cfg->block_count * sizeof(*seen));
   uint32_t b = reload_block;
   size_t count = 0, end = reload_at;
   for (;;) {
      bool found = false;
      for (size_t i = end; i-- > 0;) {
         const struct lco_instr *store = block->instructions[i];
         /* At this point p0 is the logical gate. A restore of p0 may
          * reinstall the same mask, or it may expand the active set. The CFG
          * writer is still checkable in either case. */
         if (lco_instr_predicate_writes(store) & 1)
            *crosses_p0_write = true;
         if (!store->is_spill_access ||
             (store->opcode != LCO_OPCODE_STORE_SM_B32 && store->opcode != LCO_OPCODE_STORE_SM_B8))
            continue;
         const unsigned store_width = store->opcode == LCO_OPCODE_STORE_SM_B32 ? 4 : 1;
         struct lco_spill_range written;
         if (!lco_spill_range(block, i, store_width, invocations, &written)) {
            if (error && size)
               snprintf(error, size, "unrecognized LDS store at bb%u instruction %zu", b, i);
            return LCO_ERROR_UNSUPPORTED;
         }
         if (written.end <= want.start || want.end <= written.start)
            continue;
         if (want.start != written.start || width != store_width ||
             load->spill_origin != store->spill_origin) {
            if (error && size)
               snprintf(error, size, "LDS reload bb%u expects t%u at [%u,%u), "
                        "store bb%u has t%u at [%u,%u)", reload_block,
                        load->spill_origin - 1, want.start, want.end, b,
                        store->spill_origin - 1, written.start, written.end);
            return LCO_ERROR_INVALID_IR;
         }
         if (store_width == 4 &&
             (store->srcs[0].kind != LCO_INDEX_TEMP ||
              store->srcs[0].value != load->spill_origin - 1)) {
            if (error && size)
               snprintf(error, size, "LDS store bb%u does not read expected victim t%u",
                        b, load->spill_origin - 1);
            return LCO_ERROR_INVALID_IR;
         }
         if (written.base_temp != want.base_temp) {
            if (error && size)
               snprintf(error, size, "LDS reload bb%u and store bb%u use different lane bases",
                        reload_block, b);
            return LCO_ERROR_UNSUPPORTED;
         }
         found = true;
         break;
      }
      if (!found) {
         if (b == 0) {
            if (error && size)
               snprintf(error, size, "LDS offset %u reload bb%u has an entry path without a store for t%u",
                        want.start, reload_block, load->spill_origin - 1);
            return LCO_ERROR_INVALID_IR;
         }
         for (size_t i = cfg->pred_start[b]; i < cfg->pred_start[b + 1]; ++i) {
            const uint32_t pred = cfg->preds[i];
            if (cfg->reachable[pred] && !seen[pred]) {
               seen[pred] = true;
               pending[count++] = pred;
            }
         }
      }
      if (!count)
         return LCO_SUCCESS;
      b = pending[--count];
      block = program->blocks[b];
      end = block->instruction_count;
   }
}

enum lco_status
lco_ir_spill_verify_lds_slots(struct lco_program *program, unsigned invocations,
                              unsigned *cross_domain_reloads, char *error, size_t size)
{
   struct lco_cfg cfg = {0};
   bool *seen = NULL;
   uint32_t *pending = NULL;
   enum lco_status result = LCO_SUCCESS;
   *cross_domain_reloads = 0;
   for (uint32_t b = 0; b < program->block_count && result == LCO_SUCCESS; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count && result == LCO_SUCCESS; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (!instr->is_spill_access ||
             (instr->opcode != LCO_OPCODE_LOAD_SM_B32 && instr->opcode != LCO_OPCODE_LOAD_SM_U8))
            continue;
         instr->same_domain_lds_reload = false;
         if (!pending) {
            bool oom;
            if (!lco_cfg_build_checked(program, &cfg, &oom, error, size))
               return oom ? LCO_ERROR_OUT_OF_MEMORY : LCO_ERROR_INVALID_IR;
            seen = calloc(cfg.block_count, sizeof(*seen));
            pending = calloc(cfg.block_count, sizeof(*pending));
            if (!seen || !pending) {
               if (error && size)
                  snprintf(error, size, "out of memory checking LDS spill slots");
               result = LCO_ERROR_OUT_OF_MEMORY;
               break;
            }
         }
         if (cfg.reachable[b]) {
            bool crosses_p0_write = false;
            result = lco_check_lds_reload(program, &cfg, b, i, invocations, seen,
                                          pending, &crosses_p0_write, error, size);
            *cross_domain_reloads += crosses_p0_write;
            instr->same_domain_lds_reload = result == LCO_SUCCESS && !crosses_p0_write &&
                                            instr->opcode == LCO_OPCODE_LOAD_SM_B32;
         }
      }
   }
   free(seen);
   free(pending);
   lco_cfg_finish(&cfg);
   return result;
}

/* The LDS region of one spill class.
 *
 * The first call of a class lays the region out at the top of the shader's
 * shared allocation and records it.  Later calls park into the same region: the
 * slot table's lifetimes are offsets from that base, so re-basing them would
 * make every recorded slot a different address - which is why slot reuse across
 * the retry loop never happened.  A region that is full is left alone and a
 * fresh one is laid out at the top, exactly as before.
 *
 * False means no region can hold this many slots (the shader already uses the
 * LDS window). */
static bool
lco_ir_spill_class_region(struct lco_program *program,
                          enum lco_reg_class reg_class, unsigned slots,
                          unsigned total, unsigned bytes_per_lane,
                          unsigned *base)
{
   const unsigned index = (unsigned)reg_class;
   struct lco_spill_prologue *prologue = &program->spill_prologue;
   const uint64_t per_slot = (uint64_t)total * bytes_per_lane;
   if (index < LCO_REG_CLASS_COUNT && prologue->lds_region_valid[index]) {
      if (slots <= prologue->lds_slots[index]) {
         *base = prologue->lds_base[index];
         return true;
      }
      /* The region is the topmost allocation, so it can grow instead of being
       * abandoned.  Growing keeps every slot number where it is, and with them
       * the lifetimes the table recorded; opening a second region would move
       * every slot and start the table over - which is what made the retry loop
       * spend a region per attempt. */
      const uint64_t end =
         (uint64_t)prologue->lds_base[index] + prologue->lds_bytes[index];
      const uint64_t want = (uint64_t)prologue->lds_base[index] +
                            (uint64_t)slots * per_slot;
      if (per_slot && end == program->shared_size &&
          want <= program->lds_limit) {
         prologue->lds_slots[index] = slots;
         prologue->lds_bytes[index] = (unsigned)(want - prologue->lds_base[index]);
         *base = prologue->lds_base[index];
         return true;
      }
   }
   /* A class's region is laid out once.  Re-laying it out moves every slot, and
    * the accesses already emitted for the earlier base would then read the
    * wrong words - which is exactly the aliasing the fuzz found (region base 80,
    * then a second layout at base 320 in the middle of the same batch, with the
    * slot table reset in between).  Growing is the only way to add slots; when
    * growth is impossible this fails closed and the victim is refused instead
    * of silently re-basing. */
   if (index < LCO_REG_CLASS_COUNT && prologue->lds_region_valid[index])
      return false;
   unsigned region_base = 0, region_bytes = 0;
   if (!lco_ir_spill_lds_layout_sized(program, slots, total,
                                      bytes_per_lane, &region_base,
                                      &region_bytes))
      return false;
   /* The region may never start inside the shader's own shared window, whatever
    * the window's alignment: an unaligned size used to put the first slot on
    * top of a word the program writes itself (measured: window 92 B, base 80
    * B).  The layout function aligns up to 16; this is the invariant that has to
    * hold for every path. */
   if (region_base < program->shared_size)
      return false;
   if (index < LCO_REG_CLASS_COUNT) {
      prologue->lds_base[index] = region_base;
      prologue->lds_slots[index] = slots;
      prologue->lds_bytes[index] = region_bytes;
      prologue->lds_region_valid[index] = true;
   }
   /* The slots move with the base, so what the table knows about them does not
    * apply to the new region. */
   lco_spill_slot_reset(prologue, region_base);
   *base = region_base;
   return true;
}


/* The three facts the spill rewrite reads from the live ranges, taken once per
 * batch instead of rebuilding the ranges for every victim.
 *
 * A rebuild per victim cost a whole-program CFG and dataflow walk to answer
 * "how many definitions has this temporary, where is its single definition,
 * and does its range wrap inside that block" - three numbers about one value.
 * pressure_spill built the ranges 84 times in one compilation and 83 of those
 * came from the retry loop; mask_depth200 spent 6.6 s a compile, 1.2 s now.
 *
 * Two of the three are not indices.  Parking a value inserts a store behind its
 * definition and reloads at its readers, so every insertion moves the
 * instructions behind it; an index read after the previous victim was rewritten
 * names a different instruction.  The definition is therefore remembered as the
 * instruction itself - identity survives insertion - and its index is looked up
 * when the store site is chosen.  lco_live_range_wraps_in_def_block() compares
 * the definition with the range start inside one block, which is an order, and
 * insertion preserves order. */
struct spill_victim_facts {
   uint32_t temp;
   uint32_t range;
   uint32_t range_count;
   uint32_t def_block;
   struct lco_instr *def;
   bool wraps;
};

/* Where the definition of one victim is now, resolved against the program as
 * it stands.  An instruction index from the snapshot would be stale - parking a
 * value inserts a store behind its definition and reloads at its readers, which
 * moves every instruction behind the insertion - so the definition is found by
 * identity instead.  A value without a single definition (a phi value) has no
 * single site: the caller takes the multi-definition path, and def_at stays
 * SIZE_MAX so the "past the end" rejection is what an unresolvable site gets. */
struct spill_victim_site {
   size_t def_at;
   uint32_t block;
   bool wraps;
   bool multi_definition;
};

static struct spill_victim_site
spill_victim_site_of(const struct lco_program *program,
                     const struct spill_victim_facts *fact)
{
   struct spill_victim_site site = {.def_at = SIZE_MAX, .block = UINT32_MAX};
   site.multi_definition = fact->range_count > 1;
   if (site.multi_definition || fact->range_count != 1)
      return site;
   site.block = fact->def_block;
   site.wraps = fact->wraps;
   if (fact->def) {
      const struct lco_block *defined_in = program->blocks[site.block];
      for (size_t at = 0; at < defined_in->instruction_count; ++at)
         if (defined_in->instructions[at] == fact->def) {
            site.def_at = at;
            break;
         }
   }
   return site;
}

static bool
spill_victim_facts_take(const struct lco_program *program,
                        const struct lco_live_ranges *ranges,
                        const struct lco_spill_selection *selection,
                        struct spill_victim_facts **facts)
{
   free(*facts);
   *facts = NULL;
   if (!selection->count)
      return true;
   struct spill_victim_facts *taken = calloc(selection->count, sizeof(*taken));
   if (!taken)
      return false;
   for (unsigned i = 0; i < selection->count; ++i) {
      struct spill_victim_facts *fact = &taken[i];
      const uint32_t temp = selection->items[i].temp;
      fact->temp = temp;
      fact->range = selection->items[i].range;
      fact->range_count = temp < ranges->temp_count ? ranges->count[temp] : 0;
      if (fact->range_count != 1)
         continue;
      const struct lco_live_range *range = &ranges->ranges[ranges->start[temp]];
      fact->def_block = range->def_block;
      fact->wraps = lco_live_range_wraps_in_def_block(range);
      if (fact->def_block < program->block_count) {
         const struct lco_block *block = program->blocks[fact->def_block];
         if (block && range->def_instr < block->instruction_count)
            fact->def = block->instructions[range->def_instr];
      }
   }
   *facts = taken;
   return true;
}

/* Rebuild the block graph and the live ranges for the program as it stands.
 * The retry loop calls this only where something reads them - the pressure
 * measure and the selection at a batch boundary - instead of at the top of every
 * iteration; a batch that stops the search does not pay for a build it never
 * reads. */
static bool
spill_ranges_refresh(struct lco_program *program, struct lco_cfg *cfg,
                     struct lco_liveness *live,
                     struct lco_live_ranges *ranges)
{
   lco_live_ranges_finish(ranges);
   lco_liveness_finish(live);
   lco_cfg_finish(cfg);
   memset(cfg, 0, sizeof(*cfg));
   if (lco_cfg_build(program, cfg) && cfg->resolvable &&
       lco_liveness_build_with_cfg(program, cfg, live) &&
       lco_live_ranges_build_with(program, ranges, cfg, live) &&
       lco_cfg_compute_idom(cfg) && lco_cfg_compute_loop_depth(cfg))
      return true;
   lco_live_ranges_finish(ranges);
   lco_liveness_finish(live);
   lco_cfg_finish(cfg);
   return false;
}

/* Turn the caller's value list into this loop's batch.
 *
 * The loop below only ever consumes a selection: temporaries plus the range the
 * caller is looking at.  A caller that already chose the victims (the convex
 * allocator, which knows the interval that failed) hands them over here and the
 * rewrite runs unchanged - same slot picker, same store/reload shapes, same
 * refusals.  Duplicates count once, and a value with no range in this program is
 * dropped: nothing can be parked that has no definition.
 */
static bool
spill_forced_selection(const uint8_t *dockable, uint32_t original_temps,
                       const struct lco_live_ranges *ranges,
                       const uint32_t *victims, unsigned victim_count,
                       struct lco_spill_selection *selection)
{
   struct lco_spill_choice *items = calloc(victim_count, sizeof(*items));
   if (!items)
      return false;
   unsigned count = 0;
   for (unsigned i = 0; i < victim_count; ++i) {
      const uint32_t temp = victims[i];
      if (temp >= original_temps || !dockable[temp])
         continue;
      bool duplicate = false;
      for (unsigned j = 0; j < count; ++j)
         if (items[j].temp == temp) {
            duplicate = true;
            break;
         }
      if (duplicate)
         continue;
      items[count].temp = temp;
      items[count].range = ranges->start[temp];
      ++count;
   }
   selection->items = items;
   selection->count = count;
   selection->peak_before = selection->peak_after = 0;
   selection->point_before = selection->point_after = 0;
   return true;
}

static bool
lco_ir_spill_program_class(struct lco_program *program,
                           enum lco_reg_class reg_class,
                           unsigned reserve_registers, unsigned local_size,
                           uint32_t at_block, uint32_t at_instr,
                           unsigned slots_wanted,
                           uint32_t scratch_descriptor_offset,
                           const uint32_t *forced_victims,
                           unsigned forced_victim_count, bool skip_if_lds_full,
                           unsigned *parked_out,
                           bool *changed, char *error, size_t error_size)
{
   if (changed)
      *changed = false;
   if (parked_out)
      *parked_out = 0;
   /* A NULL program is a no-op: both public entries forward their argument
    * without a second check, and their own guard reads "program && ..."
    * (SPILL-002).  It has to be tested before the first dereference below. */
   if (!program)
      return true;
   if (program->spill_prologue.watermark == 0)
      program->spill_prologue.watermark = program->next_temp;
   /* Read the knob here so the diagnostic below can name it. */
   unsigned forced_count = 0;
   {
      const char *force = lco_flag_value(LCO_FLAG_IR_SPILL_FORCE);
      if (force && *force)
         forced_count = (unsigned)strtoul(force, NULL, 0);
   }
   spill_report_enter(program, reg_class, local_size, reserve_registers,
                      forced_count, scratch_descriptor_offset);
   if (!program->block_count)
      return true;
   /* Where the slots can live: compute has a workgroup-sized LDS region, a
    * vertex stage has no workgroup and parks values in the driver's scratch
    * buffer (lco_abi.h LCO_ABI_VS_SCRATCH_*).  A stage with neither carrier
    * cannot be rescued and leaves the program untouched. */
   const bool scratch = reg_class == LCO_REG_VGPR &&
                        program->stage == MESA_SHADER_VERTEX &&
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
   const unsigned bytes_per_lane = reg_class == LCO_REG_LANE_MASK ? 1u : 4u;
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr,
              "ir-spill: enter blocks=%zu local=%u,%u,%u at=%u/%u slots=%u"
              " shared=%u\n",
              program->block_count, local[0], local[1], local[2], at_block,
              at_instr, slots_wanted, program->shared_size);
   /* Keep spill slots immediately after the shader's declared shared
    * allocation.  The lane-mask and VGPR spill classes run one after the
    * other, so shared_size is the allocation cursor for both: a later class
    * starts after the bytes already reserved by an earlier class.  Looking for
    * an arbitrary SM-memory instruction here is not a valid way to distinguish
    * user LDS from compiler-generated spill accesses and can reserve the whole
    * remaining 128 KiB for the first class. */
   const struct lco_live_ranges *ranges = lco_program_live_ranges(program);
   unsigned peak = 0;
   if (!ranges || !lco_ir_spill_class_pressure(program, ranges, reg_class,
                                               &peak, NULL, NULL))
      return false;

   /* An explicit retry can account for ties or pins outside the pressure
    * model. A forced pass can park a value only when the file has a live one. */
   const unsigned register_limit = reg_class == LCO_REG_LANE_MASK
                                      ? 256u
                                      : lco_vgpr_limit(program);
   const unsigned file_limit =
      register_limit - MIN2(reserve_registers, register_limit);
   const unsigned forced = reg_class == LCO_REG_VGPR ? forced_count : 0;
   const unsigned forced_limit = peak ? peak - 1 : 0;
   const unsigned limit = forced ? forced_limit : file_limit;
   const unsigned slots = MAX2(slots_wanted, peak > limit ? peak - limit : 0);
   if (!slots) {
      spill_report_no_spill(reg_class, peak);
      return true;
   }

   unsigned base = 0;
   if (scratch) {
      const uint64_t aligned = ((uint64_t)program->scratch_size + 3u) & ~UINT64_C(3);
      if (aligned + (uint64_t)slots * 4u > LCO_SCRATCH_MAX_BYTES)
         return false;
      base = (unsigned)aligned;
   } else if (!lco_ir_spill_class_region(program, reg_class, slots, total,
                                         bytes_per_lane, &base)) {
      /* The early mask spill is optional. Only a refusal before the first
       * IR edit may leave allocation to the normal retry path. */
      if (skip_if_lds_full)
         return true;
      program->failure = LCO_FAILURE_SPILL_LDS_CAPACITY;
      if (error && error_size)
         snprintf(error, error_size, "the %s spill needs %u LDS slots",
                  reg_class == LCO_REG_LANE_MASK ? "lane-mask" : "VGPR", slots);
      return false;
   }
   lco_program_invalidate_live_ranges(program);
   /* An allocator retry must satisfy its physical limit even when a forced
    * pass would otherwise reduce the current peak by only one. */
   const unsigned effective_limit = slots_wanted ? MIN2(limit, file_limit) : limit;
   const unsigned per_slot = total ? total * bytes_per_lane : 0;
   unsigned slot_cap = 0;
   if (scratch) {
      slot_cap = base < LCO_SCRATCH_MAX_BYTES
                    ? (LCO_SCRATCH_MAX_BYTES - base) / 4u
                    : 0;
   } else if (per_slot && base < program->lds_limit) {
      /* The slot table uses indices relative to this class's original base,
       * including when a later allocation attempt grows the same region. */
      const unsigned reserved = program->spill_prologue.lds_bytes[reg_class];
      const uint64_t region_end = (uint64_t)base + reserved;
      const unsigned room = region_end < program->shared_size
                               ? reserved : program->lds_limit - base;
      slot_cap = room / per_slot;
   }
   /* Temps from this pass onwards are its own: address, reload and store
    * address temporaries.  They must never be victims. */
   /* The watermark is the program's, not this call's: a later rewrite must not
    * treat an earlier one's reload results as victims.  Captured at the top of
    * the first rewrite, before it creates anything. */
   const uint32_t original_temps = program->spill_prologue.watermark;
   /* A spill that needs more than this is beyond what this pass should attempt,
    * and an unbounded loop here hangs on programs whose peak barely moves. */
   if (slot_cap > LCO_IR_SPILL_MAX_SLOTS)
      slot_cap = LCO_IR_SPILL_MAX_SLOTS;
   struct lco_spill_place place = {
      .buffer = scratch,
      .local = local,
      .base = base,
      .bytes_per_lane = bytes_per_lane,
   };
   if (scratch) {
      /* The carrier's setup and its per-invocation stride are established by
       * the program's first rewrite and reused by the rest (see
       * lco_ir_spill_prepare_scratch), so this call can only take the slots the
       * frozen stride still has room for. */
      const unsigned prepared_slots =
         slots > base / 4u ? slots - base / 4u : slots;
      if (!lco_ir_spill_prepare_scratch(program, scratch_descriptor_offset,
                                        prepared_slots, &place, error,
                                        error_size)) {
         if (error && error_size)
            snprintf(error, error_size,
                     "the scratch carrier has no room for %u more slots",
                     prepared_slots);
         return false;
      }
      const unsigned frozen = program->spill_prologue.stride_bytes / 4u;
      slot_cap = frozen > program->spill_prologue.next_slot
                    ? frozen - program->spill_prologue.next_slot
                    : 0u;
      if (slot_cap > LCO_IR_SPILL_MAX_SLOTS)
         slot_cap = LCO_IR_SPILL_MAX_SLOTS;
   }
   /* The LDS carrier addresses slots through the invocation's word offset;
    * computing it once at the entry turns every store and reload into a single
    * immediate add (see lco_ir_spill_insert_lane_word).  The temporary is
    * created after the watermark, so it can never be a victim itself. */
   if (!scratch) {
      if (!lco_ir_spill_insert_lane_word(program, &place.lane_word,
                                         bytes_per_lane, error, error_size))
         return false;
      place.lane_word_valid = true;
   }

   struct lco_spill_prologue *prologue = &program->spill_prologue;
   if (!prologue->slots) {
      prologue->slots = calloc(1, sizeof(*prologue->slots));
      if (!prologue->slots) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         if (error && error_size)
            snprintf(error, error_size, "out of memory building spill slot table");
         return false;
      }
   }
   struct lco_instr *terminator = NULL;
   unsigned spilled = 0;
   struct {
      unsigned no_def, past_end, no_slot, no_read;
   } rejected = {0};
   /* The set of values this pass can actually park, decided once (see
    * lco_ir_spill_dockable_set).  The per-victim checks below stay as a safety
    * net, so the picker does not have to rediscover them by retrying. */
   /* Declared before the first `goto dockable_fail` so the exit path can free
    * them unconditionally. */
   bool *slot_seen = NULL;
   uint32_t *slot_stack = NULL;
   uint8_t *dock_reasons = NULL;
   struct lco_spill_selection selection = {0};
   struct spill_victim_facts *facts = NULL;
   struct lco_cfg cfg = {0};
   struct lco_liveness live = {0};
   struct lco_live_ranges live_ranges = {0};
   bool ranges_fresh = spill_ranges_refresh(program, &cfg, &live, &live_ranges);
   uint8_t *dockable = NULL;
   if (!ranges_fresh)
      goto dockable_fail;
   dockable = lco_ir_spill_dockable_set(
      program, reg_class, original_temps, &cfg, &live_ranges, &dock_reasons,
      error, error_size);
   if (!dockable)
      goto dockable_fail;
   /* A new rewrite: the slot table's instruction pointers belong to the program
    * an earlier one ran on, so the epoch moves and the lifetime test falls back
    * to reachability for those slots instead of dereferencing them.  The scratch
    * carrier also re-bases its slots at place.first_slot, so its table starts
    * empty. */
   if (++prologue->slot_epoch_current == 0)
      prologue->slot_epoch_current = 1;
   if (scratch)
      lco_spill_slot_reset(prologue, place.first_slot);
   /* Reachability scratch for the lifetime test: allocated once for the whole
    * call, because a query that allocates can fail in the middle of a rewrite
    * the pass has already half-applied. */
   /* The table describes one carrier region, so a class that parks into a
    * different one has to start over: slot 3 of the lane-mask region is not slot
    * 3 of the VGPR region, and the block numbers recorded for one of them say
    * nothing about the other.  Two classes only interleave in the retry loop,
    * where the regions are kilometres apart in the layout, so this is exact and
    * costs nothing when one class spills. */
   if (!scratch && prologue->slot_base_valid && base != prologue->slot_base)
      lco_spill_slot_reset(prologue, base);
   const size_t cfg_blocks = program->block_count ? program->block_count : 1;
   slot_seen = calloc(cfg_blocks, sizeof(*slot_seen));
   slot_stack = calloc(cfg_blocks, sizeof(*slot_stack));
   if (!slot_seen || !slot_stack)
      goto dockable_fail;
   /* Do not select a value more than once.  A spill adds its own store use of
    * the original definition, so that value can remain live in the rewritten
    * IR even though all of its original reads now use reload temporaries. */
   uint32_t tried_values[LCO_IR_SPILL_MAX_SLOTS];
   /* The table's high-water mark before this call, so the invariants below can
    * tell "grew by what it parked" from "grew by something else". */
   const unsigned slot_count_entry = prologue->slot_count;
   unsigned tried_count = 0;
   const unsigned wanted = forced ? forced : slots_wanted;
   /* The values to park: chosen as a set from the measured pressure (see
    * lco_ir_spill_select), or handed in by a caller that already chose them. */
   unsigned next_choice = 0;
   /* The allocator's failure point, when the caller is the post-RA retry: the
    * selection then relieves that instruction for a fixed number of values and
    * this call spills one batch.  Without it the pass drives the model peak
    * under the file, which is a different objective and moves a point the
    * allocator never complained about (see lco_ir_spill_select). */
   const bool targeted = at_block != UINT32_MAX && at_instr != UINT32_MAX;
   /* The pressure measured on the program the previous batch produced.  The
    * plan's own number is the starting point: it describes the program the
    * first batch is chosen from. */
   unsigned last_peak = peak;
   /* The block graph does not change while values are parked: the rewrite only
    * inserts instructions, so the dominators built above serve every victim. */
   while (spilled < slot_cap) {
      if (next_choice == selection.count && (targeted || forced_victims) &&
          (spilled > 0 || (forced_victims && next_choice > 0))) {
         /* One batch is the whole answer here: re-planning would aim at a point
          * this rewrite already moved. */
         break;
      }
      if (next_choice == selection.count) {
         /* A batch is done: measure the program it produced; a peak that did
          * not fall means this carrier stopped buying registers. */
         if (!ranges_fresh) {
            if (!spill_ranges_refresh(program, &cfg, &live, &live_ranges))
               goto dockable_fail;
            ranges_fresh = true;
         }
         if (spilled > 0) {
            unsigned measured;
            uint32_t where_block, where_instr;
            if (!lco_ir_spill_class_pressure_with(program, &live_ranges, &live, reg_class,
                                                  &measured, &where_block, &where_instr))
               goto dockable_fail;
            if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
               fprintf(stderr, "ir-spill: batch done peak=%u at=%u/%u previous=%u\n",
                       measured, where_block, where_instr, last_peak);
            if (measured >= last_peak)
               break;
            last_peak = measured;
         }
         const unsigned want = wanted > spilled ? wanted - spilled : 0u;
         lco_ir_spill_selection_finish(&selection);
         next_choice = 0;
         if (forced_victims) {
            /* The caller named the values: build the batch from that list and
             * let the rewrite below decide what it can park. */
            if (!spill_forced_selection(dockable, original_temps, &live_ranges,
                                        forced_victims, forced_victim_count, &selection)) {
               lco_live_ranges_finish(&live_ranges);
               goto dockable_fail;
            }
         } else if (!lco_ir_spill_select(program, &cfg, &live, &live_ranges, reg_class,
                                         effective_limit, want, original_temps,
                                         at_block, at_instr, tried_values,
                                         tried_count, dockable, dock_reasons,
                                         &selection)) {
            lco_live_ranges_finish(&live_ranges);
            goto dockable_fail;
         }
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr,
                    "ir-spill: select class=%u limit=%u want=%u picked=%u "
                    "peak=%u->%u at=%u/%u point=%u->%u held=%u parkable=%u "
                    "pinned-dead=%u unresolved=%u "
                    "stuck=%d overlap=%u at_reads=%u%c",
                    (unsigned)reg_class, effective_limit, want, selection.count,
                    selection.peak_before, selection.peak_after, at_block,
                    at_instr, selection.point_before, selection.point_after,
                    selection.held_total, selection.held_parkable,
                    selection.held_pinned, selection.unresolved,
                    (int)selection.stuck, selection.overlap,
                    selection.reads_at_point, 10);
         /* Nothing eligible left: what is still over the limit is held by a
          * group member, a wrapped range or this pass's own temporaries. */
         if (!selection.count) {
            lco_live_ranges_finish(&live_ranges);
            break;
         }
         if (!spill_victim_facts_take(program, &live_ranges, &selection, &facts)) {
            lco_live_ranges_finish(&live_ranges);
            goto dockable_fail;
         }
         /* The batch is about to rewrite; whatever it parks moves
          * instructions, so the ranges stop describing the program here. */
         ranges_fresh = false;
      }
      const struct spill_victim_facts *fact = &facts[next_choice];
      const uint32_t victim_value = fact->temp;
      const uint32_t victim_range = fact->range;
      ++next_choice;
      const struct spill_victim_site site = spill_victim_site_of(program, fact);
      size_t def_at = site.def_at;
      const uint32_t victim_block = site.block;
      const bool victim_wraps = site.wraps;
      const bool multi_definition = site.multi_definition;
      if (victim_value >= original_temps ||
          (!multi_definition && victim_block >= program->block_count)) {
         ++rejected.no_def;
         goto reject_victim;
      }
      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr,
                 "ir-spill[%u]: victim t%u range=%u block=%u def=%zu%c",
                 spilled, victim_value, victim_range, victim_block,
                 multi_definition ? 0 : def_at, 10);

      if (multi_definition) {
         /* A phi value is stored behind every definition, so no single store
          * site exists that the lifetime test could describe: it takes a slot of
          * its own, and that slot is marked permanently taken. */
         const unsigned phi_slot = prologue->slot_count;
         unsigned reloads = 0;
         if (phi_slot >= LCO_SPILL_SLOT_SLOTS || phi_slot >= slot_cap) {
            ++rejected.no_slot;
            goto reject_victim;
         }
         if (!localize_spilled_phi_inputs(program, &cfg, victim_value))
            goto dockable_fail;
         if (!lco_ir_spill_multi_phi(program, victim_value, &place, base,
                                     local, phi_slot, bytes_per_lane, &reloads)) {
            program->failure = LCO_FAILURE_INVALID_IR;
            goto dockable_fail;
         }
         if (!reloads) {
            ++rejected.no_read;
            goto reject_victim;
         }
         (void)lco_spill_slot_take_fresh(prologue);
         if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
            fprintf(stderr,
                    "ir-spill[%u/%u]: phi victim=%u reloads=%u\n", spilled,
                    slots, victim_value, reloads);
         ++spilled;
         if (tried_count == ARRAY_SIZE(tried_values))
            break;
         tried_values[tried_count++] = victim_value;
         continue;
      }

      /* The dockable set has checked dominance at the real reader blocks,
       * including the predecessor of each phi argument. */
      struct lco_block *block = program->blocks[victim_block];
      if (def_at >= block->instruction_count) {
         ++rejected.past_end;
         goto reject_victim;
      }
      /* Which slot this value takes: the lowest one whose previous value is dead
       * at the store site.  A full table refuses the victim rather than growing
       * the region past the window. */
      const unsigned slot =
         lco_spill_slot_pick(prologue, &cfg, slot_seen, slot_stack,
                             victim_block, block, def_at);
      if (slot >= LCO_SPILL_SLOT_SLOTS || slot >= slot_cap) {
         ++rejected.no_slot;
         goto reject_victim;
      }
      if (!localize_spilled_phi_inputs(program, &cfg, victim_value))
         goto dockable_fail;
      /* On a self-edge the new reader shares the definition's block. */
      def_at = spill_victim_site_of(program, fact).def_at;
      struct lco_instr *def_instruction = block->instructions[def_at];
      /* The builder refuses to append after a terminator, because an
       * instruction behind a branch would never execute.  The spill sequence
       * has to be built first and moved into place, so this block's terminator
       * is detached for the rewrite and put back at the end of the iteration
       * (the same shape lco_prepend_entry_setup uses for the entry setup). */
      terminator = lco_ir_spill_detach_terminator(block);
      struct lco_index victim = {0};
      for (unsigned d = 0; d < block->instructions[def_at]->num_defs; ++d) {
         const struct lco_index def = block->instructions[def_at]->defs[d];
         if (def.kind == LCO_INDEX_TEMP && def.value == victim_value)
            victim = def;
      }
      if (victim.kind != LCO_INDEX_TEMP) {
         if (terminator && !lco_block_add_instr(block, terminator))
            goto dockable_fail;
         terminator = NULL;
         ++rejected.no_def;
         goto reject_victim;
      }
      unsigned reloads = 0;
      struct lco_instr *last_use_here = NULL;
      /* A loop-carried value is also read *before* its own definition inside
       * this block, and those reads have to be reloaded too: they read what the
       * previous iteration's store left in the slot, which is the value the
       * register held.  Reloading from def + 1 would leave them naming a
       * temporary nothing defines any more - that is why this shape used to be
       * refused outright. */
      if (!lco_ir_spill_reload_uses(program, block, victim_value,
                                    victim_wraps ? 0u : def_at + 1, &place,
                                    slot, reg_class, terminator, &reloads,
                                    &last_use_here))
         goto dockable_fail;
      /* Reads in other blocks, in program order: each needs its own sequence
       * there and its own terminator detach. */
      uint32_t other_block = UINT32_MAX;
      struct lco_instr *other_use = NULL;
      unsigned other_blocks = 0;
      for (size_t b = 0; b < program->block_count; ++b) {
         if (b == victim_block)
            continue;
         struct lco_block *reader = program->blocks[b];
         if (!lco_ir_spill_block_reads(reader, victim_value))
            continue;
         struct lco_instr *reader_terminator =
            lco_ir_spill_detach_terminator(reader);
         struct lco_instr *last_use_reader = NULL;
         const bool reloaded = lco_ir_spill_reload_uses(
            program, reader, victim_value, 0, &place, slot, reg_class,
            reader_terminator, &reloads, &last_use_reader);
         if (!spill_restore_terminator(reader, reader_terminator) || !reloaded)
            goto dockable_fail;
         if (other_blocks == 0) {
            other_block = (uint32_t)b;
            other_use = last_use_reader;
         }
         ++other_blocks;
      }

      if (reloads == 0) {
         /* Nothing to rewrite here: the definition's block has no read and no
          * other block reads it either.  Put the terminator back before
          * looking for the next value - leaving it out is invalid IR. */
         if (terminator && !lco_block_add_instr(block, terminator))
            goto dockable_fail;
         terminator = NULL;
         ++rejected.no_read;
         goto reject_victim;
      }
      /* The slot now holds this value: its reads are the reload sequences just
       * emitted, and a later store may take the slot once it cannot run before
       * them.  Recorded only now, because a rejected victim must not leave a
       * lifetime behind. */
      lco_spill_slot_begin(prologue, slot);
      lco_spill_slot_add(prologue, slot, victim_block, last_use_here);
      if (other_blocks)
         lco_spill_slot_add(prologue, slot, other_block, other_use);
      /* More reader blocks than the record holds: the slot stays taken for the
       * rest of the shader rather than being reused on a guess. */
      if (other_blocks > 1)
         prologue->slots->slot_read_count[slot] = LCO_SPILL_SLOT_READERS + 1u;
      if (slot >= prologue->slot_count)
         prologue->slot_count = slot + 1;

      if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr,
                 "ir-spill[%u/%u]: victim=%u def_at=%zu reloads=%u slot=%u"
                 " blocks=%u wrapped=%u%c",
                 spilled, slots, victim_value, def_at, reloads, slot,
                 other_blocks + 1u, victim_wraps ? 1u : 0u, 10);
      /* The store is built in the definition's block, whose terminator is
       * still detached. */
      struct lco_builder builder = lco_builder_init(program, block);
      builder.gate = lco_predicate(0);
      struct lco_index store_addr = lco_temp(program, LCO_REG_VGPR);
      struct lco_index store_value = victim;
      const size_t at_store = block->instruction_count;
      bool store_built = true;
      if (reg_class == LCO_REG_LANE_MASK) {
         /* Store one bit per invocation.  Each wave's lane-mask SGPR is a
          * packed 32-lane bitmap; xlane selects this invocation's bit, so LDS
          * holds the exact per-lane predicate without broadcasting a packed
          * mask through VGPRs. */
         struct lco_index xlane;
         const struct lco_index shifted = lco_temp(program, LCO_REG_VGPR);
         store_value = lco_temp(program, LCO_REG_VGPR);
         store_built = store_built &&
                       lco_spill_lane_id(program, block, &builder, &xlane) &&
                       lco_build_v_srl_b32(&builder, shifted, victim, xlane) &&
                       lco_build_v_and_b32(&builder, store_value, shifted,
                                           lco_constant(1));
      }
      struct lco_index store_offset = lco_constant(0);
      store_built = store_built &&
                    (place.buffer
                        ? lco_ir_spill_scratch_slot(&place, slot, &store_addr,
                                                    &store_offset) &&
                             lco_build_store_v_buff_b32(
                                &builder, store_value, store_addr,
                                place.descriptor, store_offset)
                        : (place.lane_word_valid
                              ? lco_ir_spill_emit_address_from_lane(
                                   &builder, store_addr, place.lane_word,
                                   base, local, slot, bytes_per_lane)
                              : lco_ir_spill_emit_address_sized(
                                   &builder, store_addr, base, local, slot,
                                   bytes_per_lane)) &&
                             (reg_class == LCO_REG_LANE_MASK
                                 ? lco_ir_spill_build_store_mask_byte(
                                      &builder, store_value, store_addr)
                                 : lco_build_store_sm_b32(
                                      &builder, store_value, store_addr)));
      if (!store_built)
         goto dockable_fail;
      struct lco_instr *access = block->instructions[block->instruction_count - 1];
      lco_mark_spill_access(access, &place, slot, victim_value);
      if (lco_instr_accepts_gate(access) &&
          def_instruction->gate.kind != LCO_INDEX_UNDEF)
         access->gate = def_instruction->gate;
      const size_t store_count = block->instruction_count - at_store;
      struct lco_instr *store_seq[9];
      if (store_count > ARRAY_SIZE(store_seq))
         goto dockable_fail;
      size_t def_index = 0;
      while (def_index < at_store && block->instructions[def_index] != def_instruction)
         ++def_index;
      if (def_index == at_store)
         goto dockable_fail;
      size_t store_at = def_index + 1;
      const size_t tail = block->instruction_count - store_count;
      memcpy(store_seq, block->instructions + tail, sizeof(*store_seq) * store_count);
      memmove(block->instructions + store_at + store_count, block->instructions + store_at,
              sizeof(*store_seq) * (tail - store_at));
      memcpy(block->instructions + store_at, store_seq, sizeof(*store_seq) * store_count);
      if (terminator && !lco_block_add_instr(block, terminator))
         goto dockable_fail;
      terminator = NULL;
      ++spilled;
      if (tried_count == ARRAY_SIZE(tried_values))
         break;
      tried_values[tried_count++] = victim_value;
      continue;
   reject_victim:
      if (tried_count < ARRAY_SIZE(tried_values)) {
         tried_values[tried_count++] = victim_value;
         continue;
      }
      break;
   }
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr, "ir-spill: done class=%u spilled=%u cap=%u limit=%u"
              " rejected no-def=%u past-end=%u no-slot=%u no-read=%u%c",
              (unsigned)reg_class, spilled, slot_cap, effective_limit,
              rejected.no_def,
              rejected.past_end,
              rejected.no_slot,
              rejected.no_read, 10);
   /* Slot numbers are program-wide: the next rewrite appends behind this
    * one's slots instead of reusing an offset something is already stored at. */
   if (!lco_ir_spill_check_slots(prologue, slot_count_entry, spilled, error,
                                 error_size)) {
      program->failure = LCO_FAILURE_INVALID_IR;
      goto dockable_fail;
   }
   if (scratch)
      program->spill_prologue.next_slot =
         place.first_slot + prologue->slot_count;
   if (spilled == 0)
      goto dockable_ok;
   /* The launch reserves exactly shared_size bytes of LDS, so the window has to
    * cover the region's end - which is the colouring's high-water mark, not the
    * number of values parked: a slot that hosts two values is still one slot. */
   if (!scratch &&
       !lco_ir_spill_grow_region(program, prologue, reg_class, base,
                                 per_slot))
      goto dockable_fail;
   if (!scratch) {
      unsigned cross_domain;
      const enum lco_status status =
         lco_ir_spill_verify_lds_slots(program, total, &cross_domain, error, error_size);
      if (status != LCO_SUCCESS) {
         program->failure = lco_failure_reason_for_status(status);
         goto dockable_fail;
      }
      if (cross_domain && lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
         fprintf(stderr, "ir-spill: %u LDS reloads cross a p0 write; "
                 "per-lane coverage unresolved\n", cross_domain);
   }
   if (changed)
      *changed = true;
   /* What the spill cost, for the metrics table: the bytes it reserved in
    * shared memory and how many values it parked.  A shader that spills without
    * a retry reports nothing else. */
   if (lco_flag_value(LCO_FLAG_IR_SPILL_STATS))
      fprintf(stderr,
              "ir-spill: parked=%u slots=%u shared=%u plan=%u base=%u per=%u"
              " region_base=%u region_slots=%u peak=%u copies=%u%c",
              spilled, prologue->slot_count, program->shared_size, slots,
              base, per_slot, prologue->slot_base,
              prologue->lds_slots[(unsigned)reg_class], (unsigned)peak,
              spill_count_copy_definitions(program), 10);
   goto dockable_ok;
dockable_fail:
   free(terminator);
   lco_ir_spill_selection_finish(&selection);
   lco_live_ranges_finish(&live_ranges);
   lco_liveness_finish(&live);
   lco_cfg_finish(&cfg);
   free(facts);
   free(dockable);
   free(dock_reasons);
   free(slot_seen);
   free(slot_stack);
   return false;
dockable_ok:
   if (parked_out)
      *parked_out = spilled;
   lco_ir_spill_selection_finish(&selection);
   lco_live_ranges_finish(&live_ranges);
   lco_liveness_finish(&live);
   lco_cfg_finish(&cfg);
   free(facts);
   free(dockable);
   free(dock_reasons);
   free(slot_seen);
   free(slot_stack);
   return true;
}

/* The parking entry the interval allocator drives (see lco_liveness.h): apply the
 * rewrite to a list of values the caller chose.
 *
 * The rewrite itself is the same one the selection path applies - same slot
 * table, same carrier, same lifetime rules - so the body belongs here.  This is
 * wired: the list is fed into the retry loop as forced candidates, and the
 * refusal (returning false with a reason) is reserved for "not one of the
 * offered values could be parked".  The comment here used to say "not wired
 * yet", which sent two people hunting for a stub that no longer existed; when
 * the state of this function changes, change this paragraph with it. */
bool
lco_ir_spill_program_victims(struct lco_program *program,
                             enum lco_reg_class reg_class,
                             const uint32_t *victims, unsigned victim_count,
                             unsigned local_size,
                             uint32_t scratch_descriptor_offset,
                             struct lco_ir_spill_park_result *result,
                             bool *changed, char *error, size_t error_size)
{
   if (result)
      memset(result, 0, sizeof(*result));
   if (changed)
      *changed = false;
   if (!lco_flag_enabled(LCO_FLAG_RA_IR_SPILL)) {
      if (error && error_size)
         snprintf(error, error_size,
                  "the IR spill is disabled (LCO_RA_IR_SPILL=0)");
      return false;
   }
   if (!program || !victims || !victim_count) {
      if (error && error_size)
         snprintf(error, error_size, "no values to park");
      return false;
   }
   const size_t failures_before = lco_alloc_failure_count();
   const unsigned slots_before = program->spill_prologue.slot_count;
   bool did = false;
   unsigned parked = 0;
   bool ok = lco_ir_spill_program_class(
      program, reg_class, 0, local_size, UINT32_MAX, UINT32_MAX, victim_count,
      scratch_descriptor_offset, victims, victim_count, false, &parked, &did, error,
      error_size);
   if ((!ok || !parked) && lco_alloc_failure_count() != failures_before) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory parking spill victims");
      return false;
   }
   if (!ok)
      return false;
   if (!parked) {
      if (error && error_size)
         snprintf(error, error_size,
                  "the rewrite refused every one of the %u values offered",
                  victim_count);
      return false;
   }
   if (result) {
      result->parked = parked;
      result->skipped = victim_count > parked ? victim_count - parked : 0;
      result->slots = program->spill_prologue.slot_count - slots_before;
   }
   if (changed)
      *changed = true;
   return true;
}

bool
lco_ir_spill_program(struct lco_program *program, unsigned reserve_vgprs,
                     unsigned local_size, uint32_t at_block, uint32_t at_instr,
                     unsigned slots_wanted, uint32_t scratch_descriptor_offset,
                     bool *changed, char *error, size_t error_size)
{
   /* A window read (an explicit source group, or one of the wide forms) pins its
    * members' registers for the whole span between the definition and the read,
    * and that pin is what keeps a 64-bit pair out of the spill entirely.  Copying
    * the members into a fresh group at the read moves the pin onto a two
    * instruction group, which leaves the members parkable one register at a time.
    *
    * Done here rather than inside the per-class pass because it edits the IR
    * before the plan reads it, and only when the program is going to need the
    * spill: a shader that fits pays neither the copies nor the registers. */
   if (program && program->stage == MESA_SHADER_COMPUTE &&
       program->local_size[0] != 0) {
      const char *force = lco_flag_value(LCO_FLAG_IR_SPILL_FORCE);
      const struct lco_live_ranges *pre = lco_program_live_ranges(program);
      const unsigned file_limit = lco_vgpr_limit(program);
      const unsigned limit =
         reserve_vgprs < file_limit ? file_limit - reserve_vgprs : 0;
      unsigned peak = 0;
      if (pre &&
          lco_ir_spill_class_pressure(program, pre, LCO_REG_VGPR, &peak, NULL,
                                      NULL) &&
          (peak > limit || slots_wanted || (force && *force))) {
         uint32_t shift = 0;
         if (lco_ir_spill_relax_window_reads(program, at_block, at_instr,
                                            &shift)) {
            lco_program_invalidate_live_ranges(program);
            /* Keep the caller's point on the instruction it named. */
            if (shift && at_instr != UINT32_MAX)
               at_instr += shift;
         }
      }
   }
   return lco_ir_spill_program_class(
      program, LCO_REG_VGPR, reserve_vgprs, local_size, at_block, at_instr,
      slots_wanted, scratch_descriptor_offset, NULL, 0, false, NULL, changed, error,
      error_size);
}

bool
lco_ir_spill_lane_masks(struct lco_program *program,
                        unsigned available_sgpr_slots, unsigned local_size,
                        bool skip_if_lds_full, bool *changed, char *error,
                        size_t error_size)
{
   if (available_sgpr_slots > 256)
      return false;
   const size_t failures = lco_alloc_failure_count();
   bool ok = lco_ir_spill_program_class(
      program, LCO_REG_LANE_MASK, 256u - available_sgpr_slots, local_size,
      UINT32_MAX, UINT32_MAX, 0, 0, NULL, 0, skip_if_lds_full, NULL, changed,
      error, error_size);
   if (!ok && lco_alloc_failure_count() != failures)
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return ok;
}

/* LDS byte address of spill slot `slot` for this invocation.  A slot uses
 * `bytes_per_lane` bytes per invocation, so the slot table stride is
 * `local_size * bytes_per_lane` and the invocation offset is
 *     base + slot * stride + lane * bytes_per_lane
 * with lane = v0 (the invocation's lane id inside the workgroup).  Emitted as
 *     v_mov_b32    addr, v0
 *     [v_sll_b32 addr, addr, 2] for four-byte slots
 *     v_add_imm_u32 addr, addr, base + slot * stride
 * The immediate is 32 bits wide; base and the whole slot table stay within
 * the physical 128 KiB LDS window.  A larger request is reported as false.
 *
 * A full per-slot stride keeps adjacent slots disjoint. */
static bool
lco_ir_spill_emit_address_sized(struct lco_builder *builder,
                                struct lco_index addr, unsigned base,
                                const unsigned local[3], unsigned slot,
                                unsigned bytes_per_lane)
{
   const unsigned local_x = local[0] ? local[0] : 1u;
   const unsigned local_y = local[1] ? local[1] : 1u;
   const unsigned local_z = local[2] ? local[2] : 1u;
   const uint64_t stride = (uint64_t)local_x * local_y * local_z *
                           bytes_per_lane;
   const uint64_t offset = base + (uint64_t)slot * stride;
   if ((bytes_per_lane != 1 && bytes_per_lane != 4) ||
       offset >= LCO_ABI_COMPUTE_LDS_BYTES)
      return false;
   if (!lco_build_v_mov_b32(builder, addr, lco_fixed(LCO_REG_VGPR, 0)))
      return false;
   /* local invocation id = v0 + local_x * (v1 + local_y * v2) */
   if (local_y > 1 || local_z > 1) {
      struct lco_index source;
      if (!lco_ir_spill_lane_source(builder, local_x, &source) ||
          !lco_build_v_mad_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 1),
                               source, addr))
         return false;
   }
   if (local_z > 1) {
      struct lco_index source;
      if (!lco_ir_spill_lane_source(builder, local_x * local_y, &source) ||
          !lco_build_v_mad_u32(builder, addr, lco_fixed(LCO_REG_VGPR, 2),
                               source, addr))
         return false;
   }
   if (bytes_per_lane == 4 &&
       !lco_build_v_sll_b32(builder, addr, addr, lco_constant(2)))
      return false;
   return lco_build_v_add_imm_u32(builder, addr, addr,
                                  lco_constant((unsigned)offset));
}

bool
lco_ir_spill_emit_address(struct lco_builder *builder, struct lco_index addr,
                          unsigned base, const unsigned local[3],
                          unsigned slot)
{
   return lco_ir_spill_emit_address_sized(builder, addr, base, local, slot,
                                          4);
}
