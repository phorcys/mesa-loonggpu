/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_pack.h"
#include "lco_passes.h"
#include "lco_cfg.h"
#include "lco_stats.h"
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>


bool
lco_program_indices_are_valid(const struct lco_program *program)
{
   if (!program)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      if (!block)
         return false;

      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!instr || instr->opcode >= LCO_OPCODE_COUNT ||
             instr->num_defs > LCO_MAX_DEFS ||
             instr->num_srcs > LCO_MAX_SRCS)
            return false;

         if (instr->gate.kind == LCO_INDEX_TEMP &&
             instr->gate.value >= program->next_temp)
            return false;

         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind == LCO_INDEX_TEMP &&
                instr->defs[d].value >= program->next_temp)
               return false;
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            if (instr->srcs[s].kind == LCO_INDEX_TEMP &&
                instr->srcs[s].value >= program->next_temp)
               return false;
         }
         /* A branch targets a block, and every pass that rewrites control flow must keep it
          * inside the block table.  Checking here names the problem at the
          * pass boundary, when the offending pass is still known. */
         if (lco_opcode_infos[instr->opcode].is_terminator &&
             (instr->opcode == LCO_OPCODE_B ||
              instr->opcode == LCO_OPCODE_CB ||
              instr->opcode == LCO_OPCODE_CZB)) {
            const unsigned target_slot =
               instr->opcode == LCO_OPCODE_B ? 0u : 1u;
            if (target_slot < instr->num_srcs) {
               const struct lco_index target = instr->srcs[target_slot];
               if (target.value >= program->block_count)
                  return false;
            }
         }
      }
   }

   return true;
}


/* FNV-1a over everything a pass can change: block layout, opcodes, operand
 * kinds and the index space.  Two consecutive rounds with the same
 * fingerprint mean the pass group reached a fixpoint. */
static uint64_t
program_fingerprint(const struct lco_program *program)
{
   uint64_t hash = UINT64_C(1469598103934665603);
#define LCO_MIX(value)                                                         \
   do {                                                                        \
      hash ^= (uint64_t)(value);                                               \
      hash *= UINT64_C(1099511628211);                                         \
   } while (0)

   LCO_MIX(program->block_count);
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      LCO_MIX(block->instruction_count);
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         LCO_MIX(instr->opcode);
         LCO_MIX(instr->num_defs);
         LCO_MIX(instr->num_srcs);
         LCO_MIX(instr->check_domain);
         LCO_MIX(instr->result_scale | (instr->clamp_result << 2));
         LCO_MIX(instr->is_memory_fence);
         LCO_MIX(instr->unnormalized_coords);
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            LCO_MIX(instr->defs[d].kind);
            LCO_MIX(instr->defs[d].reg_class);
            LCO_MIX(instr->defs[d].value);
            LCO_MIX(instr->defs[d].modifiers);
         }
         for (unsigned s = 0; s <= instr->num_srcs; ++s) {
            struct lco_index src = s == instr->num_srcs ? instr->gate : instr->srcs[s];
            LCO_MIX(src.kind);
            LCO_MIX(src.reg_class);
            LCO_MIX(src.value);
            LCO_MIX(src.modifiers);
         }
      }
   }
#undef LCO_MIX
   return hash;
}

enum lco_status
lco_optimize_program(struct lco_program *program)
{
   /* Run the index check before any pass: the hoist walks branch targets and
    * temporary indices.  Callers validate first as well, so this is defence
    * in depth. */
   if (!lco_program_indices_are_valid(program))
      return LCO_ERROR_INVALID_IR;

   struct lco_cfg phi_cfg = {0};
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (!lco_opcode_infos[instr->opcode].is_phi)
            continue;
         if (!phi_cfg.pred_start && !lco_cfg_build(program, &phi_cfg)) {
            program->failure = LCO_FAILURE_OUT_OF_MEMORY;
            return LCO_ERROR_OUT_OF_MEMORY;
         }
         if (!phi_cfg.resolvable || !lco_phi_has_inputs(instr, phi_cfg.pred_start[b + 1] - phi_cfg.pred_start[b])) {
            lco_cfg_finish(&phi_cfg);
            program->failure = LCO_FAILURE_INVALID_IR;
            return LCO_ERROR_INVALID_IR;
         }
      }
   }
   lco_cfg_finish(&phi_cfg);

   const bool fixpoint = lco_flag_value(LCO_FLAG_OPTIMIZE_FIXPOINT) != NULL;

   /* The opt-in fixpoint runs the pass group until the program stops
    * changing, capped at 64 rounds. The default path allows one follow-up
    * round to catch expressions exposed by copy propagation and DCE. */
   const unsigned max_rounds = fixpoint ? 64 : 2;
   /* LCO_TIME_STAGES prints one line per pass; this breaks the optimizer's
    * line down so a slow sub-pass can be attributed. */
   const bool time_sub = lco_debug_enabled(LCO_DEBUG_TIME);
   struct timespec sub_start = {0};
   if (time_sub)
      clock_gettime(CLOCK_MONOTONIC, &sub_start);
#define LCO_OPT_TIME(label)                                                    \
   do {                                                                        \
      if (time_sub) {                                                          \
         struct timespec sub_now;                                              \
         clock_gettime(CLOCK_MONOTONIC, &sub_now);                             \
         fprintf(stderr, "  opt: %-18s %7.2f ms\n", label,                     \
                 (sub_now.tv_sec - sub_start.tv_sec) * 1e3 +                    \
                    (sub_now.tv_nsec - sub_start.tv_nsec) / 1e6);               \
         sub_start = sub_now;                                                  \
      }                                                                        \
   } while (0)
   const char *vn_env = lco_flag_value(LCO_FLAG_VN);
   const bool vn_enabled = !vn_env || vn_env[0] != 0x30;
   uint64_t previous = 0;
   for (unsigned round = 0; round < max_rounds; ++round) {
      /* Value numbering runs before the block-local passes: it sees the
       * duplicates that span the dominator tree, they see the ones inside a
       * block with in-block redefinitions.  It needs the live ranges to tell
       * a free fold from one that adds a live range, and the demand of each
       * block to tell whether there is room.  LCO_VN=0 disables it. */
      const struct lco_live_ranges *ranges =
         vn_enabled ? lco_program_live_ranges(program) : NULL;
      LCO_OPT_TIME("live-ranges");
      const bool vn_ok =
         !vn_enabled || lco_vn_program_with_liveness(program, ranges);
      LCO_OPT_TIME("vn");
      if (!vn_ok)
         return program->failure == LCO_FAILURE_OUT_OF_MEMORY
                   ? LCO_ERROR_OUT_OF_MEMORY
                   : LCO_ERROR_INVALID_IR;
      /* Load CSE needs the ranges after value numbering redirected uses. */
      /* Phi coalescing removes the copies that copy propagation and DCE
       * would otherwise have to look past. */
      /* The boolean round trip is folded before anything looks at the
       * compares it produces. */
      /* A root fetch defines four registers; value numbering only folds
       * single-definition instructions, so the fetch is folded first. */
      /* LCO_NO_LOAD_CSE and LCO_NO_BOOL_FOLD disable those passes so the same
       * shader can be compiled with and without them and the results
       * compared. */
      const bool load_cse_ok =
         lco_flag_value(LCO_FLAG_NO_LOAD_CSE) != NULL ||
         lco_cse_pure_loads(program);
      LCO_OPT_TIME("load-cse");
      if (!load_cse_ok)
         return program->failure == LCO_FAILURE_OUT_OF_MEMORY
                   ? LCO_ERROR_OUT_OF_MEMORY
                   : LCO_ERROR_INVALID_IR;
      /* The three transforms below are kept although the corpus never takes
       * them: measured with each one's early return forced, optimize moves
       * 34.75 -> 32.94 (bool), -> 34.58 (phi) and -> 33.11 (addr) ms, i.e.
       * each is inside the +/-1.5 ms noise band or just outside it, and all
       * three together are under 1.5% of a compile.  What they need is a
       * corpus shape that exercises them, not removal - the frozen program
       * set is why that has not happened yet. */
      const bool bool_fold_ok =
         lco_flag_value(LCO_FLAG_NO_BOOL_FOLD) != NULL ||
         lco_fold_lane_mask_round_trip_program(program);
      LCO_OPT_TIME("bool-fold");
      if (!bool_fold_ok)
         return program->failure == LCO_FAILURE_OUT_OF_MEMORY
                   ? LCO_ERROR_OUT_OF_MEMORY
                   : LCO_ERROR_INVALID_IR;
      const bool phi_ok = lco_phi_coalesce_program(program);
      LCO_OPT_TIME("phi-coalesce");
      if (!phi_ok)
         return program->failure == LCO_FAILURE_OUT_OF_MEMORY
                   ? LCO_ERROR_OUT_OF_MEMORY
                   : LCO_ERROR_INVALID_IR;
      /* Value numbering is the single common-subexpression mechanism; there
       * is no block-local CSE in this chain.  A second pass would need its
       * own keys, heuristics and exclusions kept in step with it. */
      const bool hoist_ok = lco_hoist_loop_loads(program);
      LCO_OPT_TIME("hoist");
      const bool copy_ok = hoist_ok && lco_copy_propagate_program(program);
      LCO_OPT_TIME("copy-prop");
      /* Before DCE, so the address add the fold leaves behind is removed in
       * the same round it stops being needed.  Selection already folds a
       * constant addend into the access offset, so what reaches here is the
       * case selection could not: an add the program materialised into a
       * register first.  That shape is worth a corpus entry; see above. */
      const bool fold_ok = copy_ok && lco_fold_buffer_displacements(program);
      LCO_OPT_TIME("addr-fold");
      const bool dce_ok =
         fold_ok && lco_dce_liveness_program(program);
      LCO_OPT_TIME("dce");
      if (!(hoist_ok && copy_ok && dce_ok)) {
         /* Each pass records the structured reason before returning false, so
          * the failure kind is known without re-validating the index space. */
         return program->failure == LCO_FAILURE_OUT_OF_MEMORY
                   ? LCO_ERROR_OUT_OF_MEMORY
                   : LCO_ERROR_INVALID_IR;
      }
      lco_program_invalidate_live_ranges(program);
      lco_stats_phase(program, "optimizer-round", round + 1, false, LCO_SUCCESS);
      if (!fixpoint)
         continue;
      const uint64_t current = program_fingerprint(program);
      if (round && current == previous)
         return LCO_SUCCESS;
      previous = current;
   }
   if (!fixpoint)
      return LCO_SUCCESS;
   program->failure = LCO_FAILURE_OPTIMIZE_FIXPOINT;
   return LCO_ERROR_INVALID_IR;
}

