/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_builder.h"
#include "lco_flags.h"
#include "lco_ir.h"
#include "lco_mask.h"
#include "instruction_selection/lco_instruction_selection.h"
#include "lco_opcodes.h"
#include "lco_passes.h"

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Emit the entry mask setup as the first instructions of the entry block.
 * Selection pays its debt with this (lco_emit_entry_setup) and the exec-mask
 * pass calls it again after it drops the setup it found, so both producers
 * share one order: setup first, then whatever the block already held.
 *
 * The builder appends and refuses to append after a terminator, but the setup
 * belongs in front of whatever the block already ends with (the single-block
 * fragment shaders end in exit).  The terminator is detached around the
 * emission and re-attached before the new instructions are rotated to the
 * front.  A detached or re-attached terminator leaves exactly `before`
 * original instructions in place, so rotating the emitted instructions one at
 * a time keeps their relative order and the originals'. */
static bool
lco_prepend_entry_setup(struct lco_program *program, struct lco_block *entry,
                        char *error, size_t error_size)
{
   struct lco_instr *terminator = NULL;
   if (entry->instruction_count > 0) {
      struct lco_instr *last =
         entry->instructions[entry->instruction_count - 1];
      if (lco_opcode_infos[last->opcode].is_terminator) {
         terminator = last;
         lco_block_remove_instr_at(entry, entry->instruction_count - 1);
      }
   }
   const size_t before = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   if (!lco_emit_entry_mask(program, entry, &builder, error, error_size)) {
      /* Restore the terminator so the failure path leaves a well-formed block
       * behind, then classify the failure as an allocation one: the emitter
       * only allocates, it does not produce an operand the builder rejects. */
      if (terminator)
         (void)lco_block_add_instr(entry, terminator);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   const size_t added = entry->instruction_count - before;
   if (terminator && !lco_block_add_instr(entry, terminator)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   LCO_ASSERT(entry->instruction_count >= before + added);
   for (size_t i = 0; i < added; ++i) {
      /* At iteration i the i-th emitted instruction sits at before+i and the
       * previous ones already occupy [0, i); shifting the `before` original
       * instructions right by one keeps their relative order. */
      struct lco_instr *moved = entry->instructions[before + i];
      memmove(&entry->instructions[i + 1], &entry->instructions[i],
              before * sizeof(*entry->instructions));
      entry->instructions[i] = moved;
   }
   return true;
}


/* A compute shader that uses a packed dot product has to keep s0 at zero.
 *
 * The dot-product encoding carries an extra scalar selector in LO[23:16] -
 * outside every field the mnemonic row names - and the hardware adds the
 * scalar it selects to the result; template 0 names s0.  Nothing in the
 * compute prelude zeroes s0: staging s0 as the result-store descriptor base
 * adds it to every dot-product result as a constant bias.  Zeroing s0 once at
 * the entry, and keeping the allocator out of the slot (lco_ra_init_pools),
 * makes the implicit term zero instead of "whatever s0 happened to hold".
 *
 * Only programs that contain a dot product pay for it: one instruction and one
 * SGPR. */
static bool
lco_emit_dp4a_zero_slot(struct lco_program *program, char *error,
                        size_t error_size)
{
   if (program->stage != MESA_SHADER_COMPUTE || program->block_count == 0 ||
       !lco_program_uses_dp4a(program))
      return true;
   struct lco_block *entry = program->blocks[0];
   for (size_t i = 0; i < entry->instruction_count; ++i) {
      const struct lco_instr *instr = entry->instructions[i];
      if (instr->num_defs < 1 || instr->defs[0].kind != LCO_INDEX_FIXED ||
          instr->defs[0].reg_class != LCO_REG_SGPR ||
          instr->defs[0].value != 0)
         continue;
      /* Already zeroed (this function runs once per producer and a program can
       * be selected and then compiled). */
      if (instr->opcode == LCO_OPCODE_S_MOV_IMM_B32 ||
          instr->opcode == LCO_OPCODE_S_MOV_B32)
         return true;
      break;
   }

   struct lco_instr *terminator = NULL;
   if (entry->instruction_count > 0) {
      struct lco_instr *last = entry->instructions[entry->instruction_count - 1];
      if (lco_opcode_infos[last->opcode].is_terminator) {
         terminator = last;
         lco_block_remove_instr_at(entry, entry->instruction_count - 1);
      }
   }
   const size_t before = entry->instruction_count;
   struct lco_builder builder = lco_builder_init(program, entry);
   if (!lco_build_s_mov_imm_b32(&builder, lco_fixed(LCO_REG_SGPR, 0),
                                lco_constant(0))) {
      if (terminator)
         (void)lco_block_add_instr(entry, terminator);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   const size_t added = entry->instruction_count - before;
   if (terminator && !lco_block_add_instr(entry, terminator)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   for (size_t i = 0; i < added; ++i) {
      struct lco_instr *moved = entry->instructions[before + i];
      memmove(&entry->instructions[i + 1], &entry->instructions[i],
              before * sizeof(*entry->instructions));
      entry->instructions[i] = moved;
   }
   return true;
}


/* Pay the ABI entry mask debt a program records in entry_mask_pending.  The
 * selector sets the flag instead of emitting into block 0 while the block is
 * still being filled: scalar descriptor loads are banked into the entry block
 * as a loop preheader and would land in front of an early setup, leaving it in
 * the middle of the block where the packer rejects it.  The selector pays the
 * debt once the CFG and the block contents are final (lco_select_program); the
 * compile pipeline pays any debt a frontend leaves behind, before the
 * post-selection validation needs the capture to be defined.  A hand-built
 * program never sets the flag and supplies its own setup. */
bool
lco_emit_entry_setup(struct lco_program *program, char *error,
                     size_t error_size)
{
   if (!lco_emit_dp4a_zero_slot(program, error, error_size))
      return false;
   if (!program->entry_mask_pending)
      return true;
   if (program->block_count == 0) {
      if (error && error_size)
         snprintf(error, error_size, "program has no entry block");
      return false;
   }
   /* A frontend may have emitted the setup by hand and still left the debt
    * set (the selector sets it once and pays it once).  Emitting a second
    * capture would define the same temporary twice, which the validator
    * rejects with a message that names the symptom rather than the cause, so
    * recognise the marked capture here and only clear the flag. */
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->is_entry_capture) {
            program->entry_mask_pending = false;
            return true;
         }
   }
   if (!lco_prepend_entry_setup(program, program->blocks[0], error,
                                error_size))
      return false;
   program->entry_mask_pending = false;
   return true;
}


/* Exec-mask pass.  The four-mask emission is the only mask emission: every
 * program gets per-instruction PJ2 selectors over p0..p3, and a shape the
 * emitter does not describe is a compile error instead of a silent fallback.
 * The whole-quad setup the emitter recomputes in place and the validator's
 * shape rules are the rest of the contract. */
bool
lco_insert_exec_mask(struct lco_program *program, char *error,
                     size_t error_size)
{
   struct lco_mask_emit_stats mask_stats;
   char mask_error[192] = {0};

   if (!lco_mask_emit(program, &mask_stats, mask_error, sizeof(mask_error))) {
      if (lco_flag_value(LCO_FLAG_MASK_EMIT_STATS))
         fprintf(stderr, "mask-emit: refused: %s%c",
                 mask_error[0] ? mask_error : "unknown reason", 10);
      if (error && error_size)
         snprintf(error, error_size, "the mask emission: %s",
                  mask_error[0] ? mask_error : "unknown reason");
      return false;
   }
   if (lco_flag_value(LCO_FLAG_MASK_EMIT_STATS)) {
      fprintf(stderr,
              "mask-emit: blocks=%u installs=%u inplace=%u physical=%u "
              "values=%u slots=%u fills=%u spilled=%u fallback=%u "
              "peak_live=%u gated=%u dead_copies=%u%c",
              mask_stats.blocks, mask_stats.installs,
              mask_stats.computed_installs, mask_stats.physical_installs,
              mask_stats.values, mask_stats.slots, mask_stats.fills,
              mask_stats.spilled_values, mask_stats.fallback ? 1u : 0u,
              mask_stats.peak_live_values,
              mask_stats.gated, mask_stats.copies_removed, 10);
   }
   return true;
}


/* The entry mask setup, emitted in place by the selector: the block-0 branch
 * calls this with the builder it is already filling, so the instruction order
 * and the temporaries are the selector's.  For a whole-quad shader it emits the
 * "s_mov_b32 %saved, p0 / s_wqm_b32 p0, %saved" pair, whose shape and position
 * lco_validate.c checks. */
bool
lco_emit_entry_mask(struct lco_program *program, struct lco_block *block,
                    struct lco_builder *builder, char *error,
                    size_t error_size)
{
   if (program->uses_wqm) {
      struct lco_instr *capture =
         lco_build_s_mov_b32(builder, program->saved_exec,
                             lco_fixed(LCO_REG_LANE_MASK, 0x7c));
      if (!capture ||
          !lco_build_s_wqm_b32(builder, lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                               program->saved_exec)) {
         if (error && error_size)
            snprintf(error, error_size, "failed to enter whole-quad mode");
         return false;
      }
      capture->is_entry_capture = true;
   } else {
      /* The capture reads p0: p0 holds this launch's lane mask when the wave
       * starts, one bit per active lane.  p2 and p3 hold undefined data at
       * entry, so p0 is the only register to read. */
      struct lco_index dest = program->entry_exec;
      if (dest.kind == LCO_INDEX_UNDEF)
         dest = program->logical_exec;
      struct lco_instr *capture =
         lco_build_s_mov_b32(builder, dest,
                             lco_fixed(LCO_REG_LANE_MASK, 0x7c));
      if (!capture) {
         if (error && error_size)
            snprintf(error, error_size, "failed to capture the entry lane mask");
         return false;
      }
      capture->is_entry_capture = true;
   }
   return true;
}


/* The divergent-merge mask restore: the exec-mask module owns the mask
 * emission. */
enum lco_status
lco_restore_wqm(struct lco_isel_context *ctx, char *error, size_t error_size)
{
   if (!ctx->program->uses_wqm || ctx->program->wqm_restored)
      return LCO_SUCCESS;
   if (!lco_build_s_and_b32(&ctx->builder,
                            lco_fixed(LCO_REG_LANE_MASK, 0x7c),
                            ctx->program->logical_exec, ctx->program->saved_exec)) {
      return lco_isel_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                            "failed to restore the fragment execution mask");
   }
   ctx->program->wqm_restored = true;
   return LCO_SUCCESS;
}


/* The read-only exec-mask fact layer.  Queries only; no pass has to reach into
 * srcs/defs itself to answer them. */
bool
lco_instr_reads_lane_mask(const struct lco_instr *instr)
{
   if (!instr)
      return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
         return true;
   return false;
}


bool
lco_instr_writes_lane_mask(const struct lco_instr *instr)
{
   if (!instr)
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
         return true;
   /* The buffer class redefines the mask in hardware without naming a mask
    * operand in the IR; the generated column is that fact. */
   return lco_opcode_infos[instr->opcode].lane_mask_clobber !=
          LCO_LANE_MASK_CLOBBER_NONE;
}
