/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_compiler.h"
#include "lco_stats.h"
#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_liveness.h"
#include "lco_resource_ssa.h"
#include "lco_ra_place.h"
#include "lco_ra_internal.h"
#include "lco_ra_verify.h"
#include "util/u_math.h"
#include <stdio.h>
#include <string.h>

#include "lco_alloc_override.h"

void
lco_ra_state_finish(struct lco_ra_state *state)
{
   free(state->conflicts.temps);
   *state = (struct lco_ra_state){0};
}

bool
lco_ra_state_clone(const struct lco_ra_state *src, struct lco_ra_state *dst)
{
   *dst = *src;
   dst->conflicts.temps = NULL;
   if (src->conflicts.count) {
      size_t bytes = src->conflicts.count * sizeof(*src->conflicts.temps);
      dst->conflicts.temps = malloc(bytes);
      if (!dst->conflicts.temps)
         return false;
      memcpy(dst->conflicts.temps, src->conflicts.temps, bytes);
   }
   return true;
}

static bool
lco_program_uses_lane_masks(const struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
               return true;
         }
         /* A fixed lane-mask operand names the same physical s0-s3 window as
          * the ordinary SGPR file, so the window must stay reserved even when
          * no instruction defines a lane-mask temporary. */
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind == LCO_INDEX_FIXED &&
                instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
               return true;
         }
      }
   }
   return false;
}


static unsigned
lco_texture_descriptor_width(const struct lco_instr *instr, unsigned source)
{
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;
   if (format == LCO_FORMAT_LOAD_V_TEX_MIP)
      return source + 1 == instr->num_srcs ? 8 : 0;

   switch (format) {
   case LCO_FORMAT_SAMP:
   case LCO_FORMAT_SAMP_B:
   case LCO_FORMAT_SAMP_C:
   case LCO_FORMAT_SAMP_D:
   case LCO_FORMAT_SAMP_L:
   case LCO_FORMAT_GATHER:
      if (source + 2 == instr->num_srcs)
         return 8;
      if (source + 1 == instr->num_srcs)
         return 4;
      return 0;
   default:
      return 0;
   }
}


/* Buffer ops encode only the base SGPR of the four-SGPR descriptor window
 * (RJ8x4); hardware reads base+1..base+3 too.  The descriptor tuple comes
 * from one multi-def scalar load, so its tail temporaries are the adjacent
 * temp indices. */
static unsigned
lco_buffer_descriptor_source(const struct lco_instr *instr, unsigned source)
{
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;

   switch (format) {
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_FMTDESC:
      return source == 1;
   /* The 8-bit load has no index operand, so its descriptor is the first
    * source (u-l-i-g family-memory "Sub-word access"). */
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
      return source == 0;
   /* The scalar buffer load encodes only the base of the same four-SGPR
    * descriptor window the vector forms use. */
   case LCO_FORMAT_LOAD_S_BUFF:
      return source == 0;
   case LCO_FORMAT_STORE_V_BUFF:
   case LCO_FORMAT_STORE_V_BUFF_BL:
   case LCO_FORMAT_STORE_V_BUFF_SUBWORD:
      return source + 2 == instr->num_srcs;
   default:
      return 0;
   }
}


/* Width of the descriptor tuple a source names, texture or buffer: both forms
 * are encoded by their base SGPR while the hardware reads the whole window. */
unsigned
lco_descriptor_width(const struct lco_instr *instr, unsigned source)
{
   const unsigned texture = lco_texture_descriptor_width(instr, source);
   if (texture > 1)
      return texture;
   return lco_buffer_descriptor_source(instr, source) ? 4 : 0;
}


/* Reserve driver-provided words even if they do not appear as operands. */
unsigned
lco_ra_mark_abi_registers(const struct lco_program *program, bool *sgpr, bool *vgpr)
{
   const bool uses_masks = lco_program_uses_lane_masks(program);
   if (program->stage == MESA_SHADER_COMPUTE) {
      for (unsigned i = 0; i < 2; ++i)
         sgpr[LCO_ABI_CS_KERNARG_SGPR_LO + i] = true;
      for (unsigned i = 0; i < LCO_ABI_CS_GROUP_ID_COUNT; ++i)
         sgpr[LCO_ABI_CS_GROUP_ID_SGPR + i] = true;
      for (unsigned v = 0; v < 3; ++v)
         vgpr[v] = true;
      if (program->needs_dp4a_zero_slot || lco_program_uses_dp4a(program))
         sgpr[0] = true;
   } else if (program->stage == MESA_SHADER_VERTEX &&
              (program->uses_ubo || program->uses_ssbo || program->uses_vertex_inputs)) {
      for (unsigned s = 0; s < 12; ++s)
         sgpr[s] = true;
   } else if ((program->stage == MESA_SHADER_FRAGMENT || program->stage == MESA_SHADER_GEOMETRY) &&
              (program->uses_ubo || program->uses_ssbo || program->uses_texture)) {
      for (unsigned s = 0; s < 8; ++s)
         sgpr[s] = true;
   }
   if (program->stage == MESA_SHADER_GEOMETRY && uses_masks) {
      static const unsigned emit_sgprs[] = {0, 1, 2, 4, 5, 6, 7, 11};
      for (unsigned i = 0; i < ARRAY_SIZE(emit_sgprs); ++i)
         sgpr[emit_sgprs[i]] = true;
   }
   if (!uses_masks)
      return 0;
   if (program->stage == MESA_SHADER_COMPUTE)
      return LCO_ABI_CS_GROUP_ID_SGPR;
   return program->stage == MESA_SHADER_GEOMETRY ? LCO_ABI_LANE_MASK_WINDOW : 4;
}

/* Mark physical words unavailable for allocation, including ABI live-ins and
 * implicit descriptor tails. After RA the same scan sees the assigned words
 * too, so SSA destruction can borrow a globally unused word to break a cycle. */
unsigned
lco_ra_mark_fixed_registers(const struct lco_program *program,
                            bool *sgpr, bool *vgpr)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_index domain = instr->gate;
         if (domain.kind == LCO_INDEX_FIXED && lco_storage_class(domain) == LCO_REG_SGPR &&
             domain.value < LCO_ABI_ORDINARY_SGPR_COUNT)
            sgpr[domain.value] = true;
         for (unsigned k = 0; k < instr->num_defs + instr->num_srcs; ++k) {
            const bool source = k >= instr->num_defs;
            const struct lco_index index =
               source ? lco_instr_read_operand(instr, k - instr->num_defs) : instr->defs[k];
            if (index.kind != LCO_INDEX_FIXED)
               continue;
            if (lco_storage_class(index) == LCO_REG_SGPR &&
                index.value < LCO_ABI_ORDINARY_SGPR_COUNT) {
               const unsigned width = source ?
                  MAX2(1, lco_descriptor_width(instr, k - instr->num_defs)) : 1;
               for (unsigned word = index.value;
                    word < MIN2(index.value + width, LCO_ABI_ORDINARY_SGPR_COUNT); ++word)
                  sgpr[word] = true;
            } else if (index.reg_class == LCO_REG_VGPR &&
                       index.value < LCO_ABI_VISIBLE_VGPR_COUNT) {
               vgpr[index.value] = true;
            }
         }
      }
   }
   return lco_ra_mark_abi_registers(program, sgpr, vgpr);
}

bool
lco_block_insert_at(struct lco_block *block, size_t at,
                    struct lco_instr *instr)
{
   if (at > block->instruction_count)
      return false;
   if (block->instruction_count == block->instruction_capacity) {
      const size_t capacity =
         block->instruction_capacity ? block->instruction_capacity * 2 : 8;
      struct lco_instr **instructions =
         lco_realloc(block->instructions, capacity * sizeof(*instructions));
      if (!instructions)
         return false;
      block->instructions = instructions;
      block->instruction_capacity = capacity;
   }
   memmove(&block->instructions[at + 1], &block->instructions[at],
           (block->instruction_count - at) * sizeof(*block->instructions));
   block->instructions[at] = instr;
   ++block->instruction_count;
   return true;
}


bool
lco_ra_source_accepts_predicate(const struct lco_instr *instr, unsigned s)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   const bool scalar_copy = instr->opcode == LCO_OPCODE_P_COPY && instr->num_defs == 1 &&
                            instr->defs[0].reg_class == LCO_REG_SGPR;
   return (!info->is_pseudo || scalar_copy) && info->src_group_size < 2 &&
          info->two_address_src != (int)s && lco_descriptor_width(instr, s) <= 1;
}

bool
lco_ra_def_accepts_predicate(const struct lco_instr *def)
{
   if (!def || def->num_defs != 1 || def->is_entry_capture)
      return false;
   switch (def->opcode) {
   case LCO_OPCODE_S_WQM_B32:
   case LCO_OPCODE_S_MOV_B32:
   case LCO_OPCODE_S_AND_B32:
   case LCO_OPCODE_S_ANDN2_B32:
   case LCO_OPCODE_S_OR_B32:
   case LCO_OPCODE_S_XOR_B32:
      break;
   default: {
      const enum lco_format fmt = lco_opcode_infos[def->opcode].format;
      if (fmt != LCO_FORMAT_VOP2_COMPARE && fmt != LCO_FORMAT_VOP_IMM_COMPARE &&
          fmt != LCO_FORMAT_VOP2_WIDE_COMPARE)
         return false;
      break;
   }
   }
   return true;
}

/* Parked lane bitmaps compete for the same ordinary scalar words as
 * temporaries. Count each fixed operand or stage reservation once, including
 * implicit descriptor tails. Spill retries can request a tighter budget. */
uint32_t
lco_lane_mask_capacity(const struct lco_program *program)
{
   bool reserved[LCO_ABI_ORDINARY_SGPR_COUNT] = {0};
   bool vgpr[LCO_ABI_VISIBLE_VGPR_COUNT] = {0};
   lco_ra_mark_fixed_registers(program, reserved, vgpr);
   unsigned free_words = 0;
   for (unsigned s = 0; s < ARRAY_SIZE(reserved); ++s)
      free_words += !reserved[s];
   if (!free_words)
      return 0;
   return free_words - MIN2(free_words - 1, program->spill_prologue.mask_window_shrink);
}

/* Keep the bitmap's ordinary scalar uses and give each gate read a
 * short virtual interval. Final placement assigns every transfer. */
static bool
split_gate_uses(struct lco_program *program, const struct lco_spill_selection *victims)
{
   const uint32_t temps = program->next_temp;
   bool *split = calloc(temps, sizeof(*split));
   if (!split) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      program->ra.demand.valid = false;
      return false;
   }
   for (unsigned i = 0; i < victims->count; ++i)
      split[victims->items[i].temp] = true;
   unsigned fills = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *ins = block->instructions[i];
         if (ins->gate.kind != LCO_INDEX_TEMP || ins->gate.value >= temps || !split[ins->gate.value])
            continue;
         struct lco_instr *copy = lco_instr_create(LCO_OPCODE_S_MOV_B32);
         if (!copy || !lco_block_insert_instr_at(block, i, copy)) {
            free(copy);
            free(split);
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            program->ra.demand.valid = false;
            return false;
         }
         copy->is_gate_fill = true;
         copy->num_defs = copy->num_srcs = 1;
         copy->srcs[0] = ins->gate;
         copy->defs[0] = lco_temp(program, LCO_REG_LANE_MASK);
         ins->gate = copy->defs[0];
         ++i;
         ++fills;
      }
   }
   free(split);
   if (fills) {
      program->gate_stats.spills += victims->count;
      program->gate_stats.fills += fills;
      lco_program_invalidate_live_ranges(program);
   }
   return fills != 0;
}

void
lco_ra_split_plan_finish(struct lco_ra_split_plan *plan)
{
   switch (plan->edit) {
   case LCO_RA_NO_EDIT: break;
   case LCO_RA_SPLIT_GATE:
   case LCO_RA_SPILL_VECTOR:
      lco_ir_spill_selection_finish(&plan->victims);
      break;
   case LCO_RA_SAVE_SCC:
      lco_condition_plan_destroy(plan->conditions);
      break;
   case LCO_RA_PARK_SCALAR:
      lco_scalar_plan_destroy(plan->scalar);
      break;
   }
   *plan = (struct lco_ra_split_plan){0};
}

static bool
lco_ra_place_with_splits(struct lco_program *program, unsigned *num_sgprs,
                    unsigned *num_vgprs, struct lco_scalar_plan **scalar,
                    char *error, size_t error_size)
{
   const unsigned rounds = lco_ra_spill_rounds();
   bool parked_any = false;
   unsigned offered_total = 0, parked_total = 0, skipped_total = 0;
   for (unsigned round = 0; round <= rounds;) {
      if (!lco_program_start_attempt(program, error, error_size))
         return false;
      struct lco_ra_split_plan split = {.plan_scalar = scalar != NULL};
      struct lco_attempt attempt = lco_attempt_begin(program);
      const bool placed = lco_ra_plan_intervals(
         program, num_sgprs, num_vgprs, round,
         &split, error, error_size);
      lco_attempt_end(program, attempt, "convex", true, placed,
                      placed ? LCO_FAILURE_NONE : program->failure);
      if (placed || program->failure == LCO_FAILURE_OUT_OF_MEMORY ||
          program->failure == LCO_FAILURE_INVALID_IR) {
         lco_ra_split_plan_finish(&split);
         return placed;
      }

      if (split.edit == LCO_RA_SAVE_SCC) {
         bool changed = split.conditions && lco_apply_scc_splits(program, split.conditions, error, error_size);
         lco_ra_split_plan_finish(&split);
         if (!changed)
            return false;
         continue;
      }
      if (split.edit == LCO_RA_NO_EDIT)
         return false;
      if (split.edit == LCO_RA_PARK_SCALAR) {
         *scalar = split.scalar;
         return false; /* Transfer ownership to compute/graphics recovery. */
      }
      const unsigned offered = split.victims.count;
      /* A pressure refusal precedes physical writeback. SCC saves and
       * tuple transfers are already virtual IR at the reported positions. */
      if (!offered) {
         lco_ra_split_plan_finish(&split);
         return false;
      }
      if (split.edit == LCO_RA_SPLIT_GATE) {
         const bool changed = split_gate_uses(program, &split.victims);
         lco_ra_split_plan_finish(&split);
         if (!changed)
            return false;
         continue;
      }
      if (round == rounds) {
         offered_total += offered;
         if (error && error_size)
            snprintf(error, error_size,
                     "interval spill fixpoint: %u rounds, offered %u, parked %u, "
                     "skipped %u",
                     round, offered_total, parked_total, skipped_total);
         lco_ra_split_plan_finish(&split);
         return false;
      }
      /* Keep the refusal text: it names the demand and what the hook would
       * park, and the carrier's own reason is appended to it on failure. */
      char refusal[160];
      snprintf(refusal, sizeof(refusal), "%s",
               error && error[0] ? error : "refused");
      struct lco_ra_spill_round info = {0};
      if (!lco_program_start_attempt(program, error, error_size)) {
         lco_ra_split_plan_finish(&split);
         return false;
      }
      const bool parked = lco_ra_park_vector_victims(
         program, &split.victims, program->local_size[0], &info, error, error_size);
      lco_ra_split_plan_finish(&split);
      offered_total += offered;
      parked_total += info.parked;
      skipped_total += info.skipped;
      if (!parked) {
         if (program->failure == LCO_FAILURE_OUT_OF_MEMORY ||
             program->failure == LCO_FAILURE_INVALID_IR)
            return false;
         if (error && error_size && (!parked_any || !error[0]))
            snprintf(error, error_size, "%s", refusal);
         return false;
      }
      /* The carrier rewrote the IR: it has to still be a valid program before
       * the next placement consumes it (a reload result is a temporary, so
       * "no TEMP operands" is not the check - validity is). */
      if (!lco_validate_program(program, false, error,
                                error_size)) {
         program->failure = LCO_FAILURE_INVALID_IR;
         return false;
      }
      parked_any = true;
      ++round;
   }
   return false;

}

bool
lco_program_has_virtual_gates(const struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->gate.kind == LCO_INDEX_TEMP)
            return true;
   }
   return false;
}

bool
lco_assign_registers(struct lco_program *program, unsigned *num_sgprs,
                     unsigned *num_vgprs, char *error, size_t error_size)
{
   if (!program || !num_sgprs || !num_vgprs) {
      if (error && error_size)
         snprintf(error, error_size, "invalid register allocation arguments");
      if (program)
         program->failure = LCO_FAILURE_INVALID_IR;
      return false;
   }
   if (lco_program_has_virtual_gates(program))
      return lco_assign_gated_registers(program, num_sgprs, num_vgprs, error, error_size);
   return lco_ra_place_prepared(program, num_sgprs, num_vgprs, error, error_size);
}

bool
lco_ra_place_prepared(struct lco_program *program,
                      unsigned *num_sgprs, unsigned *num_vgprs, char *error, size_t error_size)
{
   return lco_ra_place_with_scalar_plan(program, num_sgprs, num_vgprs, NULL, error, error_size);
}

bool
lco_ra_place_with_scalar_plan(struct lco_program *program, unsigned *num_sgprs, unsigned *num_vgprs,
                              struct lco_scalar_plan **scalar, char *error, size_t error_size)
{
   if (scalar) {
      lco_scalar_plan_destroy(*scalar);
      *scalar = NULL;
   }
   /* Predicate placement or spilling can insert a fill between two block
    * parameters. All parameters already exist on entry; allocate them before
    * any fill can consume the first one and release its register. */
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      size_t first = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *ins = block->instructions[i];
         if (!lco_opcode_infos[ins->opcode].is_phi)
            continue;
         if (i != first) {
            memmove(block->instructions + first + 1, block->instructions + first,
                    (i - first) * sizeof(*block->instructions));
            block->instructions[first] = ins;
            lco_program_invalidate_live_ranges(program);
         }
         ++first;
      }
   }
   return lco_ra_place_with_splits(program, num_sgprs, num_vgprs, scalar, error, error_size);
}
