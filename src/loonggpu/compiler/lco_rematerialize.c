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
      force_pressure || lco_flag_enabled(LCO_FLAG_REMAT_PRESSURE);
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
      if (pressure_mode ) {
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
         uint32_t class_limit[LCO_REG_CLASS_COUNT] = {
            [LCO_REG_SGPR] = LCO_ABI_ORDINARY_SGPR_COUNT,
            [LCO_REG_VGPR] = lco_vgpr_limit(program),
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
   struct lco_cfg edge_cfg = {0};
   for (size_t b = 0; success && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; success && i < block->instruction_count; ++i) {
         struct lco_instr *phi = block->instructions[i];
         if (!lco_opcode_infos[phi->opcode].is_phi)
            continue;
         for (unsigned s = 0; success && s < phi->num_srcs; ++s) {
            const struct lco_index src = phi->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temp_count || !needed[src.value])
               continue;
            if (!edge_cfg.pred_start && !lco_cfg_build(program, &edge_cfg)) {
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               success = false;
               break;
            }
            if (!edge_cfg.resolvable) {
               program->failure = LCO_FAILURE_INVALID_IR;
               success = false;
               break;
            }
            success = lco_insert_phi_refill(program, &edge_cfg, b, phi, s,
                                        def_opcode[src.value], def_src[src.value]);
            inserted += success;
         }
      }
   }
   lco_cfg_finish(&edge_cfg);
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
            if (lco_instr_accepts_gate(move))
               move->gate = def_instr[src.value]->gate;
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
              "lco: remat marked %u value(s), inserted %u move(s)\n",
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
