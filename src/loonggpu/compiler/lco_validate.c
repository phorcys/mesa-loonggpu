/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_effects.h"
#include "lco_flags.h"
#include "lco_ir.h"
#include "lco_liveness.h"
#include "lco_ra_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

static bool
lco_validation_error(char *error, size_t error_size, const char *format, ...)
{
   if (error && error_size) {
      va_list args;
      va_start(args, format);
      vsnprintf(error, error_size, format, args);
      va_end(args);
   }
   return false;
}


static bool
lco_validate_is_parallel_copy(enum lco_opcode opcode)
{
   return lco_opcode_infos[opcode].is_parallel_copy;
}

/* Does the instruction write the lane-mask register \p reg (an ordinary scalar
 * number in 0x7c..0x7f)?
 *
 * The entry capture reads p0 to record the mask the wave started with, so
 * nothing may have written p0 before it.  It is the *write* that matters and
 * not "any lane-mask traffic": the four registers are ordinary scalar state,
 * the emitter parks region masks in them, and a
 * region mask that is dead can share p0 with the launch mask - which is what
 * the allocation does once the launch mask's last gate has gone by.  Reading a
 * lane-mask register, or writing one of the other three, leaves the incoming
 * mask intact.
 *
 * An opcode whose hardware form rewrites the mask in effect without naming it
 * (the buffer class) counts as writing p0: that is the register the hardware
 * rewrites. */
static bool
lco_instr_writes_mask_register(const struct lco_instr *instr, uint32_t reg)
{
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      const struct lco_index def = instr->defs[d];
      if (def.reg_class == LCO_REG_LANE_MASK && def.kind == LCO_INDEX_FIXED &&
          def.value == reg)
         return true;
   }
   return reg == LCO_PREDICATE_BASE &&
          lco_opcode_infos[instr->opcode].lane_mask_clobber !=
             LCO_LANE_MASK_CLOBBER_NONE;
}


/* Register class shared by every definition of `temp`, or false when it has
 * no definition at all or its definitions disagree.  Tied (two-address) def
 * indices name a source, not an SSA definition, and are skipped exactly as the
 * linear def scan skips them. */
static bool
lco_temp_definition_class(const struct lco_program *program, uint32_t temp,
                          enum lco_reg_class *out)
{
   bool found = false;
   enum lco_reg_class class = LCO_REG_SGPR;

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value != temp)
               continue;
            if (info->two_address_src >= 0 &&
                (unsigned)info->two_address_src + d < instr->num_srcs)
               continue;
            if (found && class != def.reg_class)
               return false;
            class = def.reg_class;
            found = true;
         }
      }
   }
   if (!found)
      return false;
   *out = class;
   return true;
}


/* Exec-mask shape.  Selection decides once whether the program needs the
 * helper-lane mask and the pipeline installs the setup, so program->uses_wqm
 * and the presence of the setup are two views of the same decision: a missing
 * setup runs divergence under the launch lane mask, and a stray one widens a
 * program that never needed it.
 *
 * The setup also has to lead the entry block, because the draw preparation
 * reads the whole-quad entry from the first instructions of block 0.  Pinning
 * the position here turns a wrong order into a compile-time failure at every
 * validation boundary instead of a draw-time rejection.
 *
 * The check runs before and after register allocation: the pre-RA form names
 * the saved_exec temporary, the after-RA form names the register it was
 * allocated to, and in both the s_wqm must expand exactly the mask its
 * s_mov_b32 captured.  The mask read is one bit per lane (lco_abi.h). */
static bool
lco_validate_exec_mask(const struct lco_program *program, bool after_ra,
                       char *error, size_t error_size)
{
   unsigned wqm_setups = 0, entry_wqm = 0;
   unsigned saved_defs = 0;
   /* Definitions of the recorded entry capture.  The shader reads the incoming
    * mask exactly once, so a second capture would read a mask the shader has
    * already rewritten. */
   unsigned capture_defs = 0;
   size_t entry_wqm_index = SIZE_MAX;
   size_t saved_def_block = SIZE_MAX, saved_def_index = SIZE_MAX;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (instr->opcode == LCO_OPCODE_S_WQM_B32) {
            ++wqm_setups;
            if (b == 0) {
               ++entry_wqm;
               if (entry_wqm_index == SIZE_MAX)
                  entry_wqm_index = i;
            }
         }
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (program->saved_exec.kind == LCO_INDEX_TEMP &&
                def.kind == LCO_INDEX_TEMP &&
                def.value == program->saved_exec.value &&
                def.reg_class == LCO_REG_SGPR) {
               if (saved_defs == 0) {
                  saved_def_block = b;
                  saved_def_index = i;
               }
               ++saved_defs;
            }
            if (program->entry_exec.kind == LCO_INDEX_TEMP &&
                def.kind == LCO_INDEX_TEMP &&
                def.value == program->entry_exec.value &&
                def.reg_class == LCO_REG_SGPR)
               ++capture_defs;
         }
      }
   }
   if (!after_ra && program->entry_exec.kind == LCO_INDEX_TEMP &&
       capture_defs > 1)
      return lco_validation_error(
         error, error_size,
         "the entry lane mask capture is defined %u times (expected at most "
         "one)",
         capture_defs);
   if (program->uses_wqm && entry_wqm == 0)
      return lco_validation_error(
         error, error_size,
         "program uses WQM but its entry block emits no mask setup");
   if (program->uses_wqm && !after_ra) {
      const struct lco_block *entry = program->blocks[0];
      if (entry_wqm_index == 0 ||
          entry_wqm_index >= entry->instruction_count) {
         return lco_validation_error(
            error, error_size,
            "the entry WQM setup has no preceding saved_exec s_mov_b32");
      }
      const struct lco_instr *setup_mov =
         entry->instructions[entry_wqm_index - 1];
      if (setup_mov->opcode != LCO_OPCODE_S_MOV_B32 ||
          setup_mov->num_defs != 1 ||
          setup_mov->defs[0].kind != program->saved_exec.kind ||
          setup_mov->defs[0].value != program->saved_exec.value ||
          setup_mov->defs[0].reg_class != program->saved_exec.reg_class)
         return lco_validation_error(
            error, error_size,
            "the entry WQM setup must be immediately preceded by the "
            "saved_exec s_mov_b32");
   }
   if (program->uses_wqm) {
      const struct lco_block *entry = program->blocks[0];
      if (entry->instruction_count < 2 ||
          entry->instructions[0]->opcode != LCO_OPCODE_S_MOV_B32 ||
          entry->instructions[1]->opcode != LCO_OPCODE_S_WQM_B32)
         return lco_validation_error(
            error, error_size,
            "the entry WQM setup must be the first two instructions of the "
            "entry block");
      const struct lco_instr *capture = entry->instructions[0];
      const struct lco_instr *expand = entry->instructions[1];
      /* The capture reads the incoming execution mask itself.  Reading any
       * other mask register would start the tracked mask from a narrowed
       * value, and the linkage check below cannot see the difference. */
      if (capture->num_srcs != 1 ||
          capture->srcs[0].kind != LCO_INDEX_FIXED ||
          capture->srcs[0].reg_class != LCO_REG_LANE_MASK ||
          capture->srcs[0].value != LCO_EXEC_MASK_REGISTER)
         return lco_validation_error(
            error, error_size,
            "the entry WQM setup must capture the incoming execution mask p0");
      if (capture->num_defs != 1 || expand->num_srcs != 1 ||
          expand->srcs[0].kind != capture->defs[0].kind ||
          expand->srcs[0].value != capture->defs[0].value ||
          expand->srcs[0].reg_class != capture->defs[0].reg_class)
         return lco_validation_error(
            error, error_size,
            "the entry s_wqm must expand the mask its leading s_mov_b32 "
            "captured");
   }
   if (program->uses_wqm && !after_ra &&
       program->saved_exec.kind == LCO_INDEX_TEMP) {
      if (saved_defs != 1)
         return lco_validation_error(
            error, error_size,
            "saved_exec temporary is defined %u times (expected one)",
            saved_defs);
      if (saved_def_block != 0 || saved_def_index >= entry_wqm_index)
         return lco_validation_error(
            error, error_size,
            "saved_exec must be defined in the entry block before its mask "
            "setup");
   }
   if (!program->uses_wqm && wqm_setups != 0)
      return lco_validation_error(error, error_size,
                                  "program emits a WQM mask setup but does not "
                                  "use WQM");
   /* The incoming mask is read once, before the shader redefines it: the
    * selector documents that ordering ("the incoming mask is read once in
    * block 0, before this shader writes the register"), and the entry
    * emission prepends the capture so nothing can get in front of it.  The
    * capture is the first definition of the recorded capture register, so the
    * rule is "nothing that touches the lane mask precedes it".
    *
    * The clobber arm is what makes this worth checking.  A buffer-class
    * instruction redefines the mask in hardware without naming it in the IR
    * (the generated lane_mask_clobber column), so a descriptor or SSBO access
    * that lands in front of the capture silently makes the shader track an
    * already-clobbered mask.
    *
    * Only the pre-allocation tier checks this: after register allocation the
    * capture register has been rewritten to whatever it was allocated to, and
    * a hand-built post-RA program's first mask read is not necessarily a
    * capture.  The WQM pair position is checked in both tiers above. */
   /* After allocation the capture can still be found because
    * lco_emit_entry_mask marks the instruction it builds.  A hand-built
    * program that supplies its own setup has no mark, so the rule only fires
    * when one exists; when it does, it must describe a real capture: at most
    * one marked instruction, a fixed SGPR destination and (unless the
    * full-mask diagnostic replaced it) a fixed p0 source.  The pre-RA tier
    * checks the same properties through the temporary index. */
   if (after_ra && program->block_count > 0) {
      size_t captures = 0;
      size_t capture_block = SIZE_MAX;
      size_t capture_index = SIZE_MAX;
      const struct lco_instr *capture = NULL;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            if (!block->instructions[i]->is_entry_capture)
               continue;
            ++captures;
            capture = block->instructions[i];
            capture_block = b;
            capture_index = i;
         }
      }
      if (captures > 1)
         return lco_validation_error(
            error, error_size,
            "the entry lane mask capture is marked %zu times (expected at "
            "most one)",
            captures);
      if (capture &&
          (capture->num_defs != 1 ||
           capture->defs[0].kind != LCO_INDEX_FIXED ||
           capture->defs[0].reg_class != LCO_REG_SGPR ||
           capture->num_srcs != 1 ||
           capture->srcs[0].kind != LCO_INDEX_FIXED ||
           capture->srcs[0].reg_class != LCO_REG_LANE_MASK ||
           capture->srcs[0].value != LCO_EXEC_MASK_REGISTER))
         return lco_validation_error(
            error, error_size,
            "the marked entry lane mask capture is not a capture into an SGPR");
      /* Position, guarded by the mark: the capture has to lead the entry
       * block.  With the mark this runs after allocation, so a scheduling or
       * spilling pass that moved a mask-touching instruction above the capture
       * cannot slip past the pre-RA check, which ran before those passes.  The
       * guard matters: a program without a capture must not be rejected for
       * sitting at SIZE_MAX. */
      if (capture && capture_block != 0)
         return lco_validation_error(
            error, error_size,
            "the marked entry lane mask capture is not in the entry block");
      if (capture) {
         const struct lco_block *entry = program->blocks[0];
         for (size_t i = 0; i < capture_index; ++i) {
            const struct lco_instr *instr = entry->instructions[i];
            if (lco_instr_writes_mask_register(instr, LCO_PREDICATE_BASE))
               return lco_validation_error(
                  error, error_size,
                  "the entry lane mask capture must lead %s in the entry block",
                  lco_opcode_infos[instr->opcode].name);
         }
      }
   }
   /* Before allocation the mark and the temporary index must agree.  The
    * after-RA tier relies on the mark alone, so a mark on the wrong instruction
    * has to fail here, where the capture temporary is still known: the WQM seed
    * defines saved_exec, the non-WQM capture defines entry_exec. */
   if (!after_ra && program->block_count > 0) {
      const struct lco_index expected =
         program->uses_wqm
            ? program->saved_exec
            : program->entry_exec;
      size_t marks = 0;
      const struct lco_instr *marked = NULL;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i)
            if (block->instructions[i]->is_entry_capture) {
               ++marks;
               marked = block->instructions[i];
            }
      }
      if (marks > 1)
         return lco_validation_error(
            error, error_size,
            "the entry lane mask capture is marked %zu times (expected at "
            "most one)",
            marks);
      if (marked && expected.kind == LCO_INDEX_TEMP &&
          !(marked->num_defs == 1 && marked->defs[0].kind == expected.kind &&
            marked->defs[0].value == expected.value))
         return lco_validation_error(
            error, error_size,
            "the marked instruction is not the entry lane mask capture");
   }
   if (!after_ra && program->block_count > 0) {
      /* The capture is the instruction that records the incoming mask in a
       * temporary.  A program whose entry_exec is a fixed register never
       * captured it - it reads p0 directly, or does not track it - so there is
       * no capture to check, and looking for "an instruction that defines p0"
       * would find a region mask the emitter parked there instead. */
      const struct lco_index capture = program->entry_exec;
      const struct lco_block *entry = program->blocks[0];
      size_t capture_index = SIZE_MAX;
      if (capture.kind == LCO_INDEX_TEMP) {
         for (size_t i = 0; i < entry->instruction_count; ++i) {
            const struct lco_instr *instr = entry->instructions[i];
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == capture.kind &&
                   instr->defs[d].value == capture.value &&
                   instr->defs[d].reg_class == capture.reg_class) {
                  capture_index = i;
                  break;
               }
            if (capture_index != SIZE_MAX)
               break;
         }
      }
      /* No recorded capture, or one the optimizer eliminated: a hand-built
       * program is free to read the mask wherever it wants, and a shader whose
       * capture has no use left does not track the incoming mask at all. */
      for (size_t i = 0; i < capture_index && capture_index != SIZE_MAX; ++i) {
         const struct lco_instr *instr = entry->instructions[i];
         if (lco_instr_writes_mask_register(instr, LCO_PREDICATE_BASE))
            return lco_validation_error(
               error, error_size,
               "the entry lane mask capture must precede %s in the entry "
               "block",
               lco_opcode_infos[instr->opcode].name);
      }
      /* The capture reads the incoming mask, not some other mask register:
       * any other source starts the tracked mask from a narrowed value.  p0 is
       * the register that holds this launch's lane mask when the wave starts,
       * so the read is the only accepted form.  The after-RA tier has the same
       * rule. */
      if (capture_index != SIZE_MAX) {
         const struct lco_instr *instr = entry->instructions[capture_index];
         if (instr->num_srcs != 1 ||
             instr->srcs[0].kind != LCO_INDEX_FIXED ||
             instr->srcs[0].reg_class != LCO_REG_LANE_MASK ||
             instr->srcs[0].value != LCO_EXEC_MASK_REGISTER)
            return lco_validation_error(
               error, error_size,
               "the entry lane mask capture must read the incoming execution "
               "mask p0");
      }
   }
   return true;
}


/* Lazily compute and cache the must-definition-on-entry answer for a
 * temporary.  The validator asks about the same temporary in several blocks;
 * the uncached query runs a full dataflow for each.  A NULL cache or an
 * allocation failure falls back to the single query. */
static bool
lco_validate_flow_definition(bool **cache, const struct lco_cfg *cfg,
                             const struct lco_program *program, uint32_t temp,
                             size_t block)
{
   if (!cache || temp >= program->next_temp)
      return lco_program_temp_defined_on_entry_cfg(cfg, program, temp, block);
   if (!cache[temp]) {
      bool *defined = malloc(cfg->block_count * sizeof(*defined));
      if (!defined ||
          !lco_program_temp_defined_on_entry_all_cfg(cfg, program, temp,
                                                     defined)) {
         free(defined);
         return lco_program_temp_defined_on_entry_cfg(cfg, program, temp,
                                                      block);
      }
      cache[temp] = defined;
   }
   return cache[temp][block];
}


/* The exception for a gated update of a loaded word is deliberately local:
 * exactly one later definition, in a dominated block under a lane gate. */
static bool
completed_parent_definition(const struct lco_program *program, const struct lco_cfg *cfg,
                            const struct lco_live_ranges *ranges, uint32_t temp,
                            size_t block, size_t at)
{
   if (ranges->count[temp] != 2 || !lco_is_parent_word_load(program->blocks[block]->instructions[at]))
      return false;
   for (unsigned r = 0; r < 2; ++r) {
      const struct lco_live_range *range = &ranges->ranges[ranges->start[temp] + r];
      if (range->def_block == block)
         continue;
      const struct lco_instr *write = program->blocks[range->def_block]->instructions[range->def_instr];
      const struct lco_opcode_info *op = &lco_opcode_infos[write->opcode];
      return lco_cfg_dominates(cfg, block, range->def_block) && write->num_defs == 1 &&
             write->gate.kind != LCO_INDEX_UNDEF && lco_format_is_lane_alu_table[op->format] &&
             !op->wait_class && op->two_address_src < 0;
   }
   return false;
}

/* The safe subset of the redefinition rule: a second non-copy definition is
 * accepted when it cannot change the meaning of an earlier value.  The second block must not have the
 * value live on entry, must dominate every use, and the value must not be
 * loop-carried or involved in a tuple/descriptor/two-address/wait shape. */
static bool
lco_validate_redefinitions_mixed(const struct lco_program *program,
                           const struct lco_cfg *cfg, bool *allow,
                           bool *resource_failure, char *error,
                           size_t error_size)
{
   const uint32_t ntemps = program->next_temp;
   if (!allow || !ntemps)
      return true;
   const bool allow_mixed = lco_flag_enabled(LCO_FLAG_ALLOW_MIXED_DEFS);
   uint32_t *defs = calloc(ntemps, sizeof(*defs));
   uint32_t *all_defs = calloc(ntemps, sizeof(*all_defs));
   bool *two_address = calloc(ntemps, sizeof(*two_address));
   if (!defs || !all_defs || !two_address) {
      free(defs);
      free(all_defs);
      free(two_address);
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(error, error_size, "out of memory");
   }
   bool multi = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind != LCO_INDEX_TEMP ||
                instr->defs[d].value >= ntemps)
               continue;
            const uint32_t t = instr->defs[d].value;
            ++all_defs[t];
            if (info->two_address_src >= 0)
               two_address[t] = true;
            else if (!info->is_value_copy && !info->is_parallel_copy &&
                     !info->is_ssa_parallel_copy)
               ++defs[t];
            if (defs[t] && all_defs[t] > 1 &&
                (allow_mixed || all_defs[t] == defs[t]))
               multi = true;
         }
      }
   }
   if (!multi) {
      free(defs);
      free(all_defs);
      free(two_address);
      return true;
   }
   if (!cfg) {
      free(defs);
      free(all_defs);
      free(two_address);
      /* The CFG is built by the caller; only a resource failure leaves it
       * NULL, and reporting that as invalid IR hides the real cause. */
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(
         error, error_size,
         "a second definition needs a resolved CFG for validation");
   }

   struct lco_live_ranges ranges = {0};
   const char *why = NULL;
   uint32_t bad = 0;
   bool oom = false;
   if (!lco_live_ranges_build(program, &ranges)) {
      why = "out of memory validating redefinitions";
      oom = true;
      goto done;
   }

   for (uint32_t t = 0; t < ntemps; ++t) {
      if (!defs[t] || all_defs[t] <= 1)
         continue;
      if (!allow_mixed && all_defs[t] != defs[t])
         continue;
      bad = t;
      if (two_address[t]) {
         why = "two-address definition in a redefined temporary";
         goto done;
      }
      if (ranges.count[t] != all_defs[t]) {
         why = "temporary has a non-copy definition without a range";
         goto done;
      }
      enum lco_reg_class cls = LCO_REG_SCC;
      bool have_cls = false;
      for (size_t r = 0; r < all_defs[t]; ++r) {
         const struct lco_live_range *range = &ranges.ranges[ranges.start[t] + r];
         if (range->def_block >= program->block_count ||
             range->def_instr >=
                program->blocks[range->def_block]->instruction_count) {
            why = "invalid definition site";
            goto done;
         }
         if (!cfg->reachable[range->def_block]) {
            why = "definition block is unreachable";
            goto done;
         }
         const struct lco_instr *def_instr =
            program->blocks[range->def_block]->instructions[range->def_instr];
         for (unsigned d = 0; d < def_instr->num_defs; ++d)
            if (def_instr->defs[d].kind == LCO_INDEX_TEMP &&
                def_instr->defs[d].value == t) {
               if (have_cls && cls != def_instr->defs[d].reg_class) {
                  why = "redefinitions change register class";
                  goto done;
               }
               cls = def_instr->defs[d].reg_class;
               have_cls = true;
            }
      }
      if (!have_cls || (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR))
         continue;
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP || src.value != t)
                  continue;
               /* All definitions are coalesced onto one register.  A use
                * is defined when some definition dominates it, or when the
                * block has a reaching definition on every path (loop header
                * reading the previous iteration). */
               /* The structural validator checks the value on every incoming
                * edge, including multiply defined words. */
               if (lco_opcode_infos[instr->opcode].is_phi)
                  continue;
               bool dominated = false;
               for (size_t r = 0; r < all_defs[t] && !dominated; ++r) {
                  const struct lco_live_range *range =
                     &ranges.ranges[ranges.start[t] + r];
                  if (b == range->def_block) {
                     if (i > range->def_instr)
                        dominated = true;
                  } else if (lco_cfg_dominates(cfg, range->def_block, b)) {
                     dominated = true;
                  }
               }
               if (!dominated &&
                   !lco_program_temp_defined_on_entry_cfg(cfg, program, t, b)) {
                  why = "use is not defined on every path";
                  goto done;
               }
            }
         }
      }
      /* Reject every shape whose implicit reads/writes the strict rule
       * cannot see. */
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            /* A value copy only moves one register; it does not add the
             * consecutive-register constraint the tuple/wait scan rejects. */
            if (allow_mixed &&
                (info->is_value_copy || info->is_parallel_copy ||
                 info->is_ssa_parallel_copy))
               continue;
            bool touches = false;
            bool reason_def_group = false;
            bool reason_src_group = false;
            bool reason_wait = false;
            bool reason_window = false;
            const unsigned tied =
               info->def_group_size ? info->def_group_size : 1;
            if (info->two_address_src >= 0)
               for (unsigned k = 0; k < tied; ++k) {
                  const unsigned s = info->two_address_src + k;
                  if (s < instr->num_srcs &&
                      instr->srcs[s].kind == LCO_INDEX_TEMP &&
                      instr->srcs[s].value == t)
                     touches = true;
               }
            for (unsigned d = 0; d < info->def_group_size; ++d)
               if (d < instr->num_defs &&
                   instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == t)
                  reason_def_group = true;
            for (unsigned s = 0; s < info->src_group_size; ++s)
               if (s < instr->num_srcs &&
                   instr->srcs[s].kind == LCO_INDEX_TEMP &&
                   instr->srcs[s].value == t)
                  reason_src_group = true;
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == t && info->wait_class &&
                   !completed_parent_definition(program, cfg, &ranges, t, b, i))
                  reason_wait = true;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const unsigned width = lco_descriptor_width(instr, s);
               const struct lco_index base = instr->srcs[s];
               if (width > 1 && base.kind == LCO_INDEX_TEMP &&
                   base.value <= t && t < base.value + width)
                  reason_window = true;
            }
            if (touches || reason_def_group || reason_src_group ||
                reason_wait || reason_window) {
               why = reason_def_group
                        ? "redefined temporary is in a definition group"
                        : reason_src_group
                             ? "redefined temporary is in a source group"
                             : reason_wait
                                  ? "redefined temporary is defined by a "
                                    "wait-class instruction"
                                  : reason_window
                                       ? "redefined temporary is inside a "
                                         "descriptor window"
                                       : "redefined temporary is used by a "
                                         "tuple/wait shape";
               goto done;
            }
         }
      }
      allow[t] = true;
   }

done:
   free(defs);
   free(all_defs);
   free(two_address);
   if (why) {
      if (oom && resource_failure)
         *resource_failure = true;
      lco_live_ranges_finish(&ranges);
      return lco_validation_error(error, error_size, "%s (t%u)", why, bad);
   }
   lco_live_ranges_finish(&ranges);
   return true;
}


static bool
lco_validate_redefinitions(const struct lco_program *program,
                           const struct lco_cfg *cfg, bool *allow,
                           bool *resource_failure, char *error,
                           size_t error_size)
{
   if (lco_flag_enabled(LCO_FLAG_ALLOW_MIXED_DEFS))
      return lco_validate_redefinitions_mixed(program, cfg, allow,
                                              resource_failure, error,
                                              error_size);

   const uint32_t ntemps = program->next_temp;
   if (!allow || !ntemps)
      return true;
   uint32_t *defs = calloc(ntemps, sizeof(*defs));
   if (!defs) {
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(error, error_size, "out of memory");
   }
   bool multi = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (info->is_value_copy || info->two_address_src >= 0)
            continue;
         for (unsigned d = 0; d < instr->num_defs; ++d)
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value < ntemps) {
               if (++defs[instr->defs[d].value] > 1)
                  multi = true;
            }
      }
   }
   if (!multi) {
      free(defs);
      return true;
   }
   if (!cfg) {
      free(defs);
      return lco_validation_error(
         error, error_size,
         "a second definition needs a resolved CFG for validation");
   }

   struct lco_live_ranges ranges = {0};
   const char *why = NULL;
   uint32_t bad = 0;
   bool oom = false;
   if (!lco_live_ranges_build(program, &ranges)) {
      why = "out of memory validating redefinitions";
      oom = true;
      goto done;
   }

   for (uint32_t t = 0; t < ntemps; ++t) {
      if (defs[t] <= 1)
         continue;
      bad = t;
      if (ranges.count[t] != defs[t]) {
         why = "temporary mixes copy and ordinary definitions";
         goto done;
      }
      enum lco_reg_class cls = LCO_REG_SCC;
      bool have_cls = false;
      bool gate_fills = true;
      for (size_t r = 0; r < defs[t]; ++r) {
         const struct lco_live_range *range = &ranges.ranges[ranges.start[t] + r];
         if (range->def_block >= program->block_count ||
             range->def_instr >=
                program->blocks[range->def_block]->instruction_count) {
            why = "invalid definition site";
            goto done;
         }
         if (!cfg->reachable[range->def_block]) {
            why = "definition block is unreachable";
            goto done;
         }
         const struct lco_instr *def_instr =
            program->blocks[range->def_block]->instructions[range->def_instr];
         gate_fills &= def_instr->is_gate_fill &&
                       def_instr->opcode == LCO_OPCODE_S_MOV_B32;
         for (unsigned d = 0; d < def_instr->num_defs; ++d)
            if (def_instr->defs[d].kind == LCO_INDEX_TEMP &&
                def_instr->defs[d].value == t) {
               if (have_cls && cls != def_instr->defs[d].reg_class) {
                  why = "redefinitions change register class";
                  goto done;
               }
               cls = def_instr->defs[d].reg_class;
               have_cls = true;
            }
      }
      if (!have_cls || (cls != LCO_REG_VGPR && cls != LCO_REG_SGPR &&
                       !(cls == LCO_REG_LANE_MASK && gate_fills))) {
         why = "redefined temporary is not VGPR/SGPR";
         goto done;
      }
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind != LCO_INDEX_TEMP || src.value != t)
                  continue;
               /* All definitions are coalesced onto one register.  A use
                * is defined when some definition dominates it, or when the
                * block has a reaching definition on every path (loop header
                * reading the previous iteration). */
               /* The structural validator checks the value on every incoming
                * edge, including multiply defined words. */
               if (lco_opcode_infos[instr->opcode].is_phi)
                  continue;
               bool dominated = false;
               for (size_t r = 0; r < defs[t] && !dominated; ++r) {
                  const struct lco_live_range *range =
                     &ranges.ranges[ranges.start[t] + r];
                  if (b == range->def_block) {
                     if (i > range->def_instr)
                        dominated = true;
                  } else if (lco_cfg_dominates(cfg, range->def_block, b)) {
                     dominated = true;
                  }
               }
               if (!dominated &&
                   !lco_program_temp_defined_on_entry_cfg(cfg, program, t, b)) {
                  why = "use is not defined on every path";
                  goto done;
               }
            }
         }
      }
      /* Reject every shape whose implicit reads/writes the strict rule
       * cannot see. */
      for (size_t b = 0; b < program->block_count; ++b) {
         const struct lco_block *block = program->blocks[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            const struct lco_instr *instr = block->instructions[i];
            const struct lco_opcode_info *info =
               &lco_opcode_infos[instr->opcode];
            bool touches = false;
            bool reason_def_group = false;
            bool reason_src_group = false;
            bool reason_wait = false;
            bool reason_window = false;
            const unsigned tied =
               info->def_group_size ? info->def_group_size : 1;
            if (info->two_address_src >= 0)
               for (unsigned k = 0; k < tied; ++k) {
                  const unsigned s = info->two_address_src + k;
                  if (s < instr->num_srcs &&
                      instr->srcs[s].kind == LCO_INDEX_TEMP &&
                      instr->srcs[s].value == t)
                     touches = true;
               }
            for (unsigned d = 0; d < info->def_group_size; ++d)
               if (d < instr->num_defs &&
                   instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == t)
                  reason_def_group = true;
            for (unsigned s = 0; s < info->src_group_size; ++s)
               if (s < instr->num_srcs &&
                   instr->srcs[s].kind == LCO_INDEX_TEMP &&
                   instr->srcs[s].value == t)
                  reason_src_group = true;
            for (unsigned d = 0; d < instr->num_defs; ++d)
               if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                   instr->defs[d].value == t && info->wait_class &&
                   !completed_parent_definition(program, cfg, &ranges, t, b, i))
                  reason_wait = true;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const unsigned width = lco_descriptor_width(instr, s);
               const struct lco_index base = instr->srcs[s];
               if (width > 1 && base.kind == LCO_INDEX_TEMP &&
                   base.value <= t && t < base.value + width)
                  reason_window = true;
            }
            if (touches || reason_def_group || reason_src_group ||
                reason_wait || reason_window) {
               why = reason_def_group
                        ? "redefined temporary is in a definition group"
                        : reason_src_group
                             ? "redefined temporary is in a source group"
                             : reason_wait
                                  ? "redefined temporary is defined by a "
                                    "wait-class instruction"
                                  : reason_window
                                       ? "redefined temporary is inside a "
                                         "descriptor window"
                                       : "redefined temporary is used by a "
                                         "tuple/wait shape";
               goto done;
            }
         }
      }
      allow[t] = true;
   }

done:
   free(defs);
   if (why) {
      if (oom && resource_failure)
         *resource_failure = true;
      lco_live_ranges_finish(&ranges);
      return lco_validation_error(error, error_size, "%s (t%u)", why, bad);
   }
   lco_live_ranges_finish(&ranges);
   return true;
}
/* An opcode outside the table is the one malformed-IR case that must be
 * rejected before any other work: the CFG builder decodes terminators through
 * lco_opcode_infos, and so does the redefinition scan, both of which run before
 * the per-instruction check inside lco_validate_program_with_cfg.  The scan
 * allocates nothing, so it is also safe on the out-of-memory path. */
bool
lco_validate_instruction_bounds(const struct lco_program *program, char *error,
                          size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block)
         return lco_validation_error(error, error_size, "missing block %zu", b);
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr || (unsigned)instr->opcode >= LCO_OPCODE_COUNT)
            return lco_validation_error(
               error, error_size,
               "block %zu instruction %zu has an opcode outside the table", b,
               i);
         if (instr->num_defs > LCO_MAX_DEFS || instr->num_srcs > LCO_MAX_SRCS)
            return lco_validation_error(error, error_size, "block %zu instruction %zu exceeds operand capacity", b, i);
      }
   }
   return true;
}

/* Virtual operands can be checked against the recorded slots directly. For
 * a physical operand, word replay compares the id to the pre-RA snapshot. */
static bool
lco_validate_value_ids(const struct lco_program *program, char *error,
                       size_t error_size)
{

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const unsigned count = instr->num_defs + instr->num_srcs;
         for (unsigned k = 0; k <= count; ++k) {
            const bool is_def = k < instr->num_defs;
            const struct lco_index index =
               is_def ? instr->defs[k] : k == count ? instr->gate : instr->srcs[k - instr->num_defs];
            if (index.value_id == 0)
               continue;
            const struct lco_value *value =
               lco_program_value(program, index.value_id);
            if (!value)
               return lco_validation_error(
                  error, error_size,
                  "block %zu instruction %zu %s names value %u, which the "
                  "program does not have", b, i,
                  is_def ? "definition" : "source", index.value_id);
            if (index.kind == LCO_INDEX_FIXED)
               continue;
            const unsigned slots =
               value->components * (value->bits == 64 ? 2u : 1u);
            bool owns = false;
            for (unsigned s = 0; s < slots && !owns; ++s)
               owns = lco_value_slot(value, s) == index.value;
            if (!owns)
               return lco_validation_error(
                  error, error_size,
                  "block %zu instruction %zu (%s) %s operand %u, temporary %u, "
                  "names value %u, whose %u slots (%u..%u) do not include it",
                  b, i, lco_opcode_infos[instr->opcode].name,
                  is_def ? "defines" : "reads", k, index.value, index.value_id,
                  slots,
                  slots ? lco_value_slot(value, 0) : 0,
                  slots ? lco_value_slot(value, slots - 1) : 0);
         }
      }
   }
   return true;
}

static bool
lco_validate_program_with_cfg(const struct lco_program *program, bool after_ra,
                              const struct lco_cfg *cfg, bool **flow_cache,
                              bool *allow_redef, bool allow_undefined_uses,
                              bool *needs_cfg,
                              bool *resource_failure, char *error,
                              size_t error_size)
{
   if (!program)
      return lco_validation_error(error, error_size, "program is NULL");
   if (!program->block_count)
      return lco_validation_error(error, error_size, "program has no blocks");
   if (!lco_validate_instruction_bounds(program, error, error_size))
      return false;
   if (!lco_validate_value_ids(program, error, error_size))
      return false;
   /* The record the mask emission left is a temporary-level fact - allocation
    * rewrites the temporaries - so this check only runs before it. */

   uint8_t *temp_state = calloc(program->next_temp, sizeof(*temp_state));
   if (program->next_temp && !temp_state) {
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(error, error_size, "out of memory");
   }
   if (allow_redef &&
       !lco_validate_redefinitions(program, cfg, allow_redef, resource_failure,
                                   error, error_size)) {
      free(temp_state);
      return false;
   }

   /* WP-14a / ENG-007: see the check inside the loop; the entry write is
    * recorded here so the "no entry zeroing at all" case can be reported once,
    * after the walk. */
   bool entry_zero_s0 = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block || block->index != b) {
         free(temp_state);
         return lco_validation_error(error, error_size,
                                     "invalid block at index %zu", b);
      }

      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr || instr->opcode >= LCO_OPCODE_COUNT) {
            free(temp_state);
            return lco_validation_error(error, error_size,
                                        "block %zu instruction %zu has invalid opcode",
                                        b, i);
         }
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->phi_swap_bundle > program->next_temp) {
            free(temp_state);
            return lco_validation_error(error, error_size,
                                        "invalid phi swap bundle at block %zu instruction %zu", b, i);
         }
         /* WP-14a / ENG-007: the packed dot product's implicit zero slot.
          *
          * The dot-product encoding names s0 in LO[23:16] and the hardware adds
          * that scalar to every lane's result, so a compute program that records
          * needs_dp4a_zero_slot must zero s0 in the entry block and nothing else
          * may write it.  The other direction - a dot product present while the
          * record is clear - is a hard error at emission
          * (lco_verify_dp4a_zero_slot in lco_entry.c), so the validator only
          * has to pin the write.  This is O(1) per instruction inside the walk
          * that is already running, so the fast tier gets it for free. */
         if (program->stage == MESA_SHADER_COMPUTE &&
             program->needs_dp4a_zero_slot && instr->num_defs >= 1 &&
             instr->defs[0].kind == LCO_INDEX_FIXED &&
             instr->defs[0].reg_class == LCO_REG_SGPR &&
             instr->defs[0].value == 0) {
            const bool entry_zero =
               b == 0 && (instr->opcode == LCO_OPCODE_S_MOV_IMM_B32 ||
                          instr->opcode == LCO_OPCODE_S_MOV_B32);
            if (!entry_zero) {
               free(temp_state);
               return lco_validation_error(
                  error, error_size,
                  "%s writes s0 in block %zu, but the dot product reads s0 as "
                  "its implicit zero slot (only the entry may write it)",
                  info->name, b);
            }
            entry_zero_s0 = true;
         }
         if (instr->unnormalized_coords &&
             info->format != LCO_FORMAT_SAMP &&
             info->format != LCO_FORMAT_SAMP_B &&
             info->format != LCO_FORMAT_SAMP_C &&
             info->format != LCO_FORMAT_SAMP_D &&
             info->format != LCO_FORMAT_SAMP_L &&
             info->format != LCO_FORMAT_GATHER &&
             info->format != LCO_FORMAT_LOAD_V_TEX_MIP) {
            free(temp_state);
            return lco_validation_error(
               error, error_size,
               "%s cannot use unnormalized texture coordinates", info->name);
         }
         if (!lco_result_modifiers_valid(instr)) {
            free(temp_state);
            return lco_validation_error(error, error_size, "%s has invalid result modifiers", info->name);
         }
         if (info->format == LCO_FORMAT_GATHER &&
             (!instr->dmask || (instr->dmask & ~0xf))) {
            free(temp_state);
            return lco_validation_error(error, error_size,
                                        "%s has invalid dmask 0x%x",
                                        info->name, instr->dmask);
         }
         if (info->format == LCO_FORMAT_CHECK &&
             (instr->check_domain & ~0xf)) {
            free(temp_state);
            return lco_validation_error(error, error_size,
                                        "%s has invalid check domain 0x%x",
                                        info->name, instr->check_domain);
         }
         if (info->is_terminator && i + 1 != block->instruction_count) {
            free(temp_state);
            return lco_validation_error(error, error_size,
                                        "%s is not last in block %zu",
                                        info->name, b);
         }
         if (info->is_phi && cfg) {
            size_t edges = cfg->pred_start[b + 1] - cfg->pred_start[b];
            if (!lco_phi_has_inputs(instr, edges)) {
               free(temp_state);
               return lco_validation_error(error, error_size,
                  "invalid phi inputs for %zu incoming edges at block %zu", edges, b);
            }
            for (size_t e = 0; e < edges; ++e) {
               size_t pred = cfg->preds[cfg->pred_start[b] + e];
               struct lco_index src = lco_phi_input(instr, program->blocks[pred], e);
               if (src.kind != LCO_INDEX_TEMP)
                  continue;
               if (src.value >= program->next_temp || after_ra ||
                   (!lco_cfg_block_defines_temp(program->blocks[pred], src.value) &&
                    !lco_validate_flow_definition(flow_cache, cfg, program, src.value, pred))) {
                  free(temp_state);
                  return lco_validation_error(error, error_size,
                     "phi input %zu reads undefined t%u on edge %zu -> %zu", e, src.value, pred, b);
               }
            }
         } else if (info->is_phi && needs_cfg) {
            *needs_cfg = true;
         }
         const bool resource_phi = instr->is_gate_phi || instr->is_coverage_phi;
         const bool phi_srcs = resource_phi
            ? instr->num_srcs == 0 && instr->defs[0].reg_class == LCO_REG_SGPR
            : instr->num_srcs >= 1 && instr->num_srcs <= info->num_srcs;
         const struct lco_index gate = instr->gate;
         const bool virtual_gate = gate.kind == LCO_INDEX_TEMP && !after_ra &&
            gate.value < program->next_temp && !gate.modifiers &&
            (gate.reg_class == LCO_REG_SGPR || gate.reg_class == LCO_REG_LANE_MASK);
         if (program->exec_ssa_sealed && gate.kind == LCO_INDEX_UNDEF && lco_instr_accepts_gate(instr)) {
            free(temp_state);
            return lco_validation_error(error, error_size, "bb%zu instruction %zu (%s): missing gate after execution SSA sealing",
                                        b, i, info->name);
         }
         if (gate.kind != LCO_INDEX_UNDEF &&
             (!lco_instr_accepts_gate(instr) ||
              (!virtual_gate && lco_gate_selector(instr) >= LCO_PREDICATE_COUNT) ||
              (virtual_gate && !allow_undefined_uses && !temp_state[gate.value] &&
               !(cfg && lco_validate_flow_definition(flow_cache, cfg, program, gate.value, b))))) {
            free(temp_state);
            return lco_validation_error(error, error_size, "%s has an invalid gate operand", info->name);
         }
         if (instr->num_defs != info->num_defs ||
             (info->is_phi ? !phi_srcs : instr->num_srcs != info->num_srcs)) {
            free(temp_state);
            return lco_validation_error(
               error, error_size,
               "%s expects %u defs/%u srcs, got %u/%u",
               info->name, info->num_defs, info->num_srcs,
               instr->num_defs, instr->num_srcs);
         }

         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index index = instr->srcs[s];
            const uint8_t type = lco_index_operand_type(index);
            if (!(info->src_types[s] & type) ||
                !lco_index_modifiers_valid(index, false, info->format)) {
               free(temp_state);
               return lco_validation_error(
                  error, error_size,
                  "invalid source %u type for %s (kind=%d class=%d value=%u)",
                  s, info->name, (int)index.kind, (int)index.reg_class,
                  index.value);
            }
            if (after_ra && index.kind == LCO_INDEX_TEMP) {
               free(temp_state);
               return lco_validation_error(error, error_size,
                                           "temporary remains after RA");
            }
            /* After RA the tie is a physical contract: the tied source and
             * its destination must be the same register.  The linear allocator
             * always satisfies it; a multi-def path that does not changes the
             * accumulation silently, so report it here instead of encoding
             * it. */
            if (after_ra && info->two_address_src >= 0 &&
                s >= (unsigned)info->two_address_src) {
               const unsigned d = s - (unsigned)info->two_address_src;
               if (d < instr->num_defs) {
                  const struct lco_index def = instr->defs[d];
                  if (def.kind != LCO_INDEX_FIXED ||
                      index.kind != LCO_INDEX_FIXED ||
                      def.value != index.value) {
                     free(temp_state);
                     return lco_validation_error(
                        error, error_size,
                        "two-address source %u of %s does not alias its "
                        "destination (src %d/%d/%u, def %d/%d/%u)",
                        s, info->name, (int)index.kind, (int)index.reg_class,
                        index.value, (int)def.kind, (int)def.reg_class,
                        def.value);
                  }
               }
            }
            const bool vdata_slot =
               info->two_address_src >= 0 &&
               s >= info->two_address_src &&
               (unsigned)(s - info->two_address_src) < instr->num_defs &&
               instr->defs[s - info->two_address_src].kind == index.kind &&
               instr->defs[s - info->two_address_src].value == index.value;
            /* A parallel copy is a simultaneous move; the identity lanes the
             * phi lowering uses as padding name the same temporary as their
             * source and destination, which is a no-op under either reading
             * order and must not be reported as an undefined read. */
            const bool parallel_identity_slot =
               lco_validate_is_parallel_copy(instr->opcode) &&
               s < instr->num_defs &&
               instr->defs[s].kind == LCO_INDEX_TEMP &&
               instr->defs[s].value == index.value;
            /* A later physical writer does not kill a virtual SCC value.
             * Its named definition must still reach this read on every edge. */
            if (!info->is_phi && index.kind == LCO_INDEX_TEMP &&
                index.reg_class == LCO_REG_SCC && index.value < program->next_temp) {
               bool local = false;
               for (size_t j = i; j && !local; --j) {
                  const struct lco_instr *writer = block->instructions[j - 1];
                  for (unsigned d = 0; d < writer->num_defs; ++d) {
                     struct lco_index dst = writer->defs[d];
                     local |= dst.kind == LCO_INDEX_TEMP && dst.reg_class == LCO_REG_SCC &&
                              dst.value == index.value;
                  }
               }
               if (!local && needs_cfg)
                  *needs_cfg = true;
               if (!local && cfg && cfg->reachable[b] &&
                   !lco_validate_flow_definition(flow_cache, cfg, program, index.value, b)) {
                  free(temp_state);
                  return lco_validation_error(error, error_size,
                     "SCC t%u has no reaching definition at block %zu instruction %zu",
                     index.value, b, i);
               }
            }
            /* A use the linear scan has not seen a definition for can still
             * be defined on every path into this block; that is the loop
             * header reading a value its latch and its preheader both write,
             * which the block-index scan reports as a later definition. */
            const bool flow_definition =
               !allow_undefined_uses && index.kind == LCO_INDEX_TEMP &&
               index.value < program->next_temp && !temp_state[index.value] &&
               !vdata_slot && !parallel_identity_slot && cfg != NULL &&
               lco_validate_flow_definition(flow_cache, cfg, program,
                                            index.value, b);
            /* A phi reads its sources on the incoming edges, not at the phi:
             * a loop header legitimately names a value the latch defines later
             * in program order.  The edge read is what the lowering has to get
             * right, and the lowered program is validated again - so this rule
             * only applies to the operands an instruction reads in place. */
            if (index.kind == LCO_INDEX_TEMP &&
                (index.value >= program->next_temp ||
                 (!info->is_phi && !allow_undefined_uses && !temp_state[index.value] &&
                  !vdata_slot && !parallel_identity_slot &&
                  !flow_definition))) {
               /* Locate the definition so the diagnostic says whether the
                * value is defined later in program order (a copy-group
                * ordering question) or is never defined at all. */
               size_t def_block = (size_t)-1, def_index = 0;
               const char *def_name = "none";
               for (size_t db = 0; db < program->block_count && def_block == (size_t)-1; ++db) {
                  const struct lco_block *dblk = program->blocks[db];
                  for (size_t di = 0; di < dblk->instruction_count; ++di) {
                     const struct lco_instr *dins = dblk->instructions[di];
                     for (unsigned dd = 0; dd < dins->num_defs; ++dd) {
                        if (dins->defs[dd].kind == LCO_INDEX_TEMP &&
                            dins->defs[dd].value == index.value) {
                           def_block = db;
                           def_index = di;
                           def_name = lco_opcode_infos[dins->opcode].name;
                           break;
                        }
                     }
                     if (def_block != (size_t)-1) break;
                  }
               }
               /* The suffix is appended to the message below, so it has to be
                * a valid string on every path - an uninitialized buffer here
                * put garbage bytes after the real text (P0 finding: the
                * "...;v_threadid_u32;Àûû)" artifact).  snprintf
                * also returns the length it *would* have written, so adding the
                * return value can walk past the end; clamp instead of trusting
                * it, or the next iteration subtracts under a size_t. */
               char pairs[1024] = "";
               size_t used = 0;
               /* defs[i] pairs with srcs[i] only in a parallel copy: walking
                * the list with the definition count would read past the sources
                * of an instruction that defines more than it consumes. */
               const unsigned copy_pairs =
                  lco_validate_is_parallel_copy(instr->opcode)
                     ? (instr->num_defs < instr->num_srcs ? instr->num_defs
                                                          : instr->num_srcs)
                     : 0;
               for (unsigned d = 0; d < copy_pairs; ++d) {
                  const char *st = instr->srcs[d].kind == LCO_INDEX_TEMP ? "t" : "?";
                  const int written =
                     snprintf(pairs + used, sizeof(pairs) - used,
                              " d%u:%s%u<-%s%u", d, "t", instr->defs[d].value,
                              st, instr->srcs[d].value);
                  if (written < 0)
                     break;
                  if ((size_t)written >= sizeof(pairs) - used) {
                     used = sizeof(pairs) - 1;
                     break;
                  }
                  used += (size_t)written;
               }
               /* Name the definition in the terms the reader needs: "no
                * definition in the program" when there is none, "defined later
                * in this block" for the copy-group ordering case, and the
                * block/instruction for a cross-block definition. */
               char where[192];
               if (def_block == (size_t)-1)
                  snprintf(where, sizeof(where), "no definition in the program");
               else if (def_block == b && def_index > i)
                  snprintf(where, sizeof(where),
                           "defined later in this block at instruction %zu by %s",
                           def_index, def_name);
               else
                  snprintf(where, sizeof(where),
                           "defined at block %zu instruction %zu by %s",
                           def_block, def_index, def_name);
               free(temp_state);
               return lco_validation_error(
                  error, error_size,
                  "use before definition t%u (block %zu instruction %zu, %s src %u; %s;%s)",
                  index.value, b, i, info->name, s, where, pairs);
            }
            /* A use the flow analysis resolved has no linear definition to
             * compare against; the definitions it relies on were checked as
             * they were scanned. */
            /* Only a definition that was actually scanned can disagree about the
             * class; a phi source read on an edge has none in this linear walk,
             * which is the case the edge-read rule above already covers. */
            if (index.kind == LCO_INDEX_TEMP && !allow_undefined_uses &&
                !parallel_identity_slot && !flow_definition &&
                temp_state[index.value] &&
                temp_state[index.value] != index.reg_class + 1) {
               free(temp_state);
               return lco_validation_error(
                  error, error_size, "register class mismatch for t%u",
                  index.value);
            }
            /* A flow-resolved use has no linear definition to compare
             * against, so ask the program's definitions directly: they must
             * agree on one class and the use must name that class. */
            if (index.kind == LCO_INDEX_TEMP && flow_definition) {
               enum lco_reg_class def_class;
               if (lco_temp_definition_class(program, index.value, &def_class) &&
                   def_class != index.reg_class) {
                  free(temp_state);
                  return lco_validation_error(
                     error, error_size,
                     "register class mismatch for t%u (defined as class %u)",
                     index.value, (unsigned)def_class);
               }
            }
         }

         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index index = instr->defs[d];
            const uint8_t type = lco_index_operand_type(index);
            if (!(info->def_types[d] & type) ||
                !lco_index_modifiers_valid(index, true, info->format)) {
               free(temp_state);
               return lco_validation_error(
                  error, error_size, "invalid definition %u type for %s", d,
                  info->name);
            }
            if (after_ra && index.kind == LCO_INDEX_TEMP) {
               free(temp_state);
               return lco_validation_error(error, error_size,
                                           "temporary remains after RA");
            }
            if (index.kind == LCO_INDEX_TEMP) {
               if (index.value >= program->next_temp) {
                  free(temp_state);
                  return lco_validation_error(error, error_size,
                                              "invalid SSA definition t%u",
                                              index.value);
               }
               /* Phi predecessor copies all write the phi temporary, which
                * is a de-SSA register, not an SSA value. */
               /* The generator ties defs[i] to srcs[two_address_src + i];
                * a tied redefinition index is in the source index space. */
               const bool two_address_def =
                  info->two_address_src >= 0 &&
                  (unsigned)info->two_address_src + d < instr->num_srcs;
               if (temp_state[index.value]) {
                  /* A phi is a de-SSA definition for the same reason the copies it
                * lowers to are: the same temporary is written once per incoming
                * edge, so a use can precede the definition in program order (a
                * loop header reads the value the latch wrote). */
               const bool de_ssa_def =
                  lco_opcode_infos[instr->opcode].is_value_copy ||
                  lco_opcode_infos[instr->opcode].is_phi;
               if (!two_address_def && !de_ssa_def) {
                     if (!allow_redef || !allow_redef[index.value]) {
                        free(temp_state);
                        if (needs_cfg) {
                           *needs_cfg = true;
                           return false;
                        }
                        return lco_validation_error(
                           error, error_size,
                           "invalid SSA definition t%u (%s in block %zu)",
                           index.value, info->name, b);
                     }
                  }
                  /* The copies a phi is lowered to all write one de-SSA
                   * register, so its class may not change between
                   * definitions: the allocator would place them in different
                   * files while every use keeps the first class. */
                  if (temp_state[index.value] != index.reg_class + 1) {
                     free(temp_state);
                     return lco_validation_error(
                        error, error_size,
                        "register class mismatch on redefinition of t%u "
                        "(%s in block %zu)",
                        index.value, info->name, b);
                  }
               }
               temp_state[index.value] = index.reg_class + 1;
            }
         }
      }
   }

   if (program->stage == MESA_SHADER_COMPUTE && program->needs_dp4a_zero_slot &&
       !entry_zero_s0) {
      free(temp_state);
      return lco_validation_error(
         error, error_size,
         "a compute dot product records the implicit s0 zero slot but no "
         "instruction zeroes s0 in the entry block");
   }
   free(temp_state);
   if (!lco_validate_exec_mask(program, after_ra, error, error_size))
      return false;
   if (error && error_size)
      error[0] = '\0';
   return true;
}


/* A temporary read from SCC must reach its defining write along every
 * incoming edge. Other writes kill the value even when nobody reads their
 * result. Fixed SCC readers intentionally consume the current physical flag. */
enum { SCC_UNCHANGED = -1, SCC_CLOBBERED = -2 };

struct lco_scc_block {
   int64_t last_write;
   int64_t needed_in;
   size_t next;
};

static bool
lco_validate_scc_aliasing(const struct lco_program *program, const struct lco_cfg *cfg,
                          const bool *selected,
                          bool *needs_cfg, bool *resource_failure, char *error,
                          size_t error_size)
{
   if (!program->next_temp || !program->block_count)
      return true;

   struct lco_scc_block *blocks = NULL;
   if (cfg) {
      blocks = calloc(program->block_count, sizeof(*blocks));
      if (!blocks) {
         if (resource_failure)
            *resource_failure = true;
         return lco_validation_error(error, error_size, "out of memory checking SCC definitions");
      }
   }
   size_t pending = SIZE_MAX;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      int64_t current = SCC_UNCHANGED, needed = SCC_UNCHANGED;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.reg_class != LCO_REG_SCC)
               continue;
            if (selected && (src.value >= program->next_temp || !selected[src.value]))
               continue;
            if (current == SCC_UNCHANGED && needed == SCC_UNCHANGED)
               needed = src.value;
            if ((current == SCC_UNCHANGED ? needed : current) != src.value) {
               free(blocks);
               return lco_validation_error(error, error_size,
                  "SCC does not hold t%u at block %zu instruction %zu", src.value, b, i);
            }
         }
         if (lco_opcode_infos[instr->opcode].scc_clobber)
            current = SCC_CLOBBERED;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.reg_class == LCO_REG_SCC)
               current = def.kind == LCO_INDEX_TEMP ? (int64_t)def.value : SCC_CLOBBERED;
         }
      }
      if (blocks)
         blocks[b] = (struct lco_scc_block){ .last_write = current, .needed_in = needed };
      if (needed == SCC_UNCHANGED)
         continue;
      if (!cfg) {
         *needs_cfg = true;
         return true;
      }
      if (cfg->reachable[b]) {
         blocks[b].next = pending;
         pending = b;
      }
   }
   /* An unchanged block propagates its successor's requirement. Each block
    * enters the worklist once, including headers reached through backedges. */
   while (pending != SIZE_MAX) {
      const size_t b = pending;
      pending = blocks[b].next;
      const int64_t needed = blocks[b].needed_in;
      if (!b || !cfg->resolvable) {
         free(blocks);
         return lco_validation_error(error, error_size,
            "cannot establish SCC t%u on entry to block %zu", (unsigned)needed, b);
      }
      for (size_t i = cfg->pred_start[b]; i < cfg->pred_start[b + 1]; ++i) {
         const size_t pred = cfg->preds[i];
         if (!cfg->reachable[pred])
            continue;
         struct lco_scc_block *p = &blocks[pred];
         if (p->last_write == SCC_UNCHANGED && p->needed_in == SCC_UNCHANGED) {
            p->needed_in = needed;
            p->next = pending;
            pending = pred;
         } else if ((p->last_write == SCC_UNCHANGED ? p->needed_in : p->last_write) != needed) {
            free(blocks);
            return lco_validation_error(error, error_size,
               "edge %zu -> %zu does not preserve SCC t%u", pred, b, (unsigned)needed);
         }
      }
   }
   free(blocks);
   return true;
}


/* A singleton class can be assigned in place exactly when every named use
 * still reaches its definition. Check at allocation, including direct MIR
 * callers and builds with optional pass validation disabled. */
bool
lco_ra_check_selected_scc(struct lco_program *program, const bool *selected, char *error, size_t error_size)
{
   bool needs_cfg = false, oom = false;
   bool ok = lco_validate_scc_aliasing(program, NULL, selected, &needs_cfg, &oom, error, error_size);
   if (ok && needs_cfg) {
      struct lco_cfg cfg = {0};
      ok = lco_cfg_build_checked(program, &cfg, &oom, error, error_size) &&
           lco_validate_scc_aliasing(program, &cfg, selected, NULL, &oom, error, error_size);
      lco_cfg_finish(&cfg);
   }
   if (!ok)
      program->failure = oom ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
   return ok;
}

/* One graph for the whole program: rebuilding it per unresolved use would make
 * the must-definition query quadratic, because each build fills its predecessor
 * lists with a scan over every block pair. */
/* \p shared_cfg, when non-NULL, receives the graph this call built instead of
 * having it freed: the dominance check that follows every boundary needs the
 * same graph, and building it twice is the largest repeated analysis in the
 * pipeline (the predecessor lists are a scan over every block pair, O(B^2) on
 * the 600-block mask corpus entry).  Ownership transfers only on a return that
 * built one; on failure the caller sees block_count == 0. */
bool
lco_validate_program_classified_shared(const struct lco_program *program,
                                       bool after_ra, bool *resource_failure,
                                       struct lco_cfg *shared_cfg,
                                       char *error, size_t error_size)
{
   if (resource_failure)
      *resource_failure = false;
   /* Before the CFG build, which decodes terminators through the table. */
   if (!lco_validate_instruction_bounds(program, error, error_size))
      return false;

   struct lco_cfg cfg = {0};
   const bool have_cfg = program->block_count != 0;
   if (have_cfg && !lco_cfg_build_checked(program, &cfg, resource_failure, error, error_size))
      return false;
   if (have_cfg && !lco_cfg_compute_idom(&cfg)) {
      /* Only the allocator can fail here; without dominance the must-definition
       * queries below would silently answer conservatively. */
      lco_cfg_finish(&cfg);
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(error, error_size, "out of memory");
   }
   /* Per-temporary cache of the must-definition query; the loop-header question
    * is asked once per temporary instead of once per use. */
   bool **flow_cache = NULL;
   if (have_cfg && program->next_temp)
      flow_cache = calloc(program->next_temp, sizeof(*flow_cache));
   bool *allow_redef = NULL;
   if (program->next_temp)
      allow_redef = calloc(program->next_temp, sizeof(*allow_redef));
   if (program->next_temp && !allow_redef) {
      if (flow_cache) {
         for (uint32_t t = 0; t < program->next_temp; ++t)
            free(flow_cache[t]);
         free(flow_cache);
      }
      lco_cfg_finish(&cfg);
      if (resource_failure)
         *resource_failure = true;
      return lco_validation_error(error, error_size, "out of memory");
   }
   const bool valid = lco_validate_program_with_cfg(
      program, after_ra, have_cfg ? &cfg : NULL, flow_cache, allow_redef,
      false, NULL, resource_failure, error, error_size);
   free(allow_redef);
   if (flow_cache) {
      for (uint32_t t = 0; t < program->next_temp; ++t)
         free(flow_cache[t]);
      free(flow_cache);
   }
   /* Named SCC temporaries may interfere. RA chooses which truth values
    * need an SGPR when their definitions cannot remain in the singleton. */
   if (shared_cfg && have_cfg)
      *shared_cfg = cfg;
   else
      lco_cfg_finish(&cfg);
   return valid;
}

bool
lco_validate_program_classified(const struct lco_program *program,
                                bool after_ra, bool *resource_failure,
                                char *error, size_t error_size)
{
   return lco_validate_program_classified_shared(program, after_ra,
                                                 resource_failure, NULL, error,
                                                 error_size);
}

bool
lco_validate_program(const struct lco_program *program, bool after_ra,
                     char *error, size_t error_size)
{
   return lco_validate_program_classified(program, after_ra, NULL, error,
                                          error_size);
}

/* Structural tier: opcode/operand tables, terminator placement, temp bounds,
 * and exec-mask shape. Ambiguous definitions delegate to the full tier.
 * This is the pass-boundary check a long debug build can
 * use without paying a CFG and a must-def dataflow per pass; contract points
 * and options->validate_ir still use the full validator. */
bool
lco_validate_program_fast_classified(const struct lco_program *program,
                                     bool after_ra, bool *resource_failure,
                                     char *error, size_t error_size)
{
   if (resource_failure)
      *resource_failure = false;
   bool needs_cfg = false;
   bool valid = lco_validate_program_with_cfg(
      program, after_ra, NULL, NULL, NULL, true, &needs_cfg, resource_failure,
      error, error_size);
   /* Spill address construction and robust access masks can redefine a
    * temporary legally. Decide that case with the same CFG check as the
    * full validator. */
   if (needs_cfg)
      return lco_validate_program_classified(program, after_ra, resource_failure,
                                             error, error_size);
   return valid;
}

bool
lco_validate_program_fast(const struct lco_program *program, bool after_ra,
                          char *error, size_t error_size)
{
   return lco_validate_program_fast_classified(program, after_ra, NULL, error,
                                               error_size);
}
