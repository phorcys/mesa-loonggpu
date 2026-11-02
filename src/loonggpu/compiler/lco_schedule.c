/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_dag.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_pack.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"


static bool
lco_block_falls_through(const struct lco_block *block)
{
   if (!block->instruction_count)
      return true;
   const struct lco_instr *last =
      block->instructions[block->instruction_count - 1];
   return last->opcode != LCO_OPCODE_B && last->opcode != LCO_OPCODE_EXIT;
}


static bool
lco_is_scalar_load(enum lco_format format)
{
   return format == LCO_FORMAT_LOAD_S_FLAT_W4 ||
          format == LCO_FORMAT_LOAD_S_FLAT_W8 ||
          format == LCO_FORMAT_LOAD_S_BUFF;
}


/* Only the uniform-buffer row loads are sunk.  The flat loads carry the
 * descriptor, push-constant and streamout words; sinking those lengthens the
 * descriptor live range instead, and they are not the pressure this pass
 * exists to remove. */
static bool
lco_is_sinkable_load(enum lco_format format)
{
   return format == LCO_FORMAT_LOAD_S_BUFF;
}


/* With LOONG_SINK_ALU a pure lane-ALU result is sunk by the same late-move,
 * so a producer and its first consumer end up adjacent and the result's live
 * range shrinks.  Lane-mask producers and consumers stay put: their order is
 * the hazard model's business, not this pass's.
 *
 * This is deliberately a single pass.  Repeating it to collapse a producer
 * chain oscillates when two independent sinkable results share a reader:
 * sinking one pushes the other left, and the next round moves that one back.
 * A fixed point has to freeze the instructions a move passed over, or use a
 * dependency-aware list scheduler. */
static bool
lco_is_sinkable_instruction(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (lco_is_sinkable_load(info->format))
      return true;
   if (!lco_flag_value(LCO_FLAG_SINK_ALU) ||
       !lco_format_is_lane_alu(info->format))
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
         return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
         return false;
   return true;
}


/* Does this instruction have to stay between a load and its hoist target?
 *
 * The memory half is the opcode's own effect.  What stays explicit is the
 * shapes that are not memory at all but order like a store: the geometry emit
 * separators and the stream writes. */
static bool
lco_load_hoist_blocker(enum lco_opcode opcode)
{
   if (lco_opcode_infos[opcode].mem_kind & LCO_MEM_WRITE)
      return true;
   switch (lco_opcode_infos[opcode].format) {
   case LCO_FORMAT_V_EMIT2:
   case LCO_FORMAT_V_EMIT3:
   case LCO_FORMAT_SIOWRROT_IMM:
   case LCO_FORMAT_SIOWRROT_IMM_C4:
   case LCO_FORMAT_SIOEXPORT:
      return true;
   default:
      return false;
   }
}

static struct lco_instr *
lco_block_take(struct lco_block *block, size_t index)
{
   struct lco_instr *instr = block->instructions[index];
   memmove(&block->instructions[index], &block->instructions[index + 1],
           (block->instruction_count - index - 1) *
              sizeof(*block->instructions));
   block->instructions[--block->instruction_count] = NULL;
   return instr;
}


/* Grow a batch so it can hold at least "required" instructions.  The batch
 * and the preheader are both reserved before any instruction is taken out
 * of its block, so an allocation failure cannot lose instructions. */
static bool
lco_batch_reserve(struct lco_instr ***batch, size_t *capacity, size_t required)
{
   if (*capacity >= required)
      return true;

   size_t new_capacity = *capacity ? *capacity : 4;
   while (new_capacity < required) {
      if (new_capacity > SIZE_MAX / 2)
         return false;
      new_capacity *= 2;
   }
   if (new_capacity > SIZE_MAX / sizeof(**batch))
      return false;

   struct lco_instr **grown = realloc(*batch, new_capacity * sizeof(*grown));
   if (!grown)
      return false;
   *batch = grown;
   *capacity = new_capacity;
   return true;
}


/* LG200 scalar flat/buffer loads hang the gfx ring when a loop re-enters
 * them, while the same loop with the load hoisted into the preheader
 * completes.  Hoist loop-invariant scalar loads out of loop headers: the loads
 * are pure constant-buffer reads, so they may move to the preheader whenever
 * their address operands are defined outside the loop and the loop body
 * contains no memory store.  Each load moves together with the check that
 * waits on it. */
bool
lco_hoist_loop_loads(struct lco_program *program)
{
   /* Diagnostic switch: the pass is required for correctness (a scalar load
    * re-entered by a loop wedges the gfx ring), so it stays on by default. */
   if (lco_flag_value(LCO_FLAG_NO_HOIST_LOADS))
      return true;
   if (program->block_count == 0)
      return true;

   const uint32_t multi_def = UINT32_MAX - 1;
   uint32_t *def_block =
      malloc(program->next_temp ? program->next_temp * sizeof(*def_block) : 1);
   bool *multi_block_def =
      program->next_temp ? calloc(program->next_temp, sizeof(*multi_block_def))
                         : NULL;
   bool *hoisted =
      program->next_temp ? calloc(program->next_temp, sizeof(*hoisted)) : NULL;
   if (!def_block || (program->next_temp && (!hoisted || !multi_block_def))) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      free(def_block);
      free(multi_block_def);
      free(hoisted);
      return false;
   }
   /* The unique defining block of each temporary, from the shared definition
    * view (lco_first_defs): a value defined in more than one block is not
    * loop-invariant, so it gets the multi_def sentinel. */
   lco_first_defs(program, NULL, def_block, multi_block_def);
   for (uint32_t t = 0; t < program->next_temp; ++t) {
      if (multi_block_def[t])
         def_block[t] = multi_def;
   }
   free(multi_block_def);
   multi_block_def = NULL;

   /* The range checks below approximate a loop body by block index.  Prove the
    * approximation from the dominator tree before trusting it: the preheader
    * has to dominate the header, and every other predecessor of the header
    * has to be inside the loop.  Without the proof a non-topological block
    * order could hide a store from the blocker scan. */
   struct lco_cfg cfg;
   const bool cfg_built = lco_cfg_build(program, &cfg);
   if (!cfg_built) {
      /* This pass needs the graph only for its dominator proof, but a build
       * failure is an allocation failure, and the scans below would run on a
       * shader whose later passes are just as likely to fail.  Stop here
       * instead of silently skipping the hoist. */
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      free(def_block);
      free(hoisted);
      return false;
   }
   const bool have_idom = cfg.resolvable && lco_cfg_compute_idom(&cfg);

   /* When the graph resolves, precompute the three answers once instead of
    * rescanning every block for each candidate header: how many forward
    * predecessors a block has, whether it has a back edge and how far that
    * loop's body reaches, and a prefix sum of "block contains a hoist
    * blocker".  The unresolvable path keeps the scans. */
   uint32_t *forward_preds_at = NULL;
   bool *has_back_edge = NULL;
   uint32_t *loop_end_at = NULL;
   uint32_t *blocker_prefix = NULL;
   const bool precomputed = cfg_built && cfg.resolvable;
   if (precomputed) {
      const size_t blocks = program->block_count;
      forward_preds_at = calloc(blocks, sizeof(*forward_preds_at));
      has_back_edge = calloc(blocks, sizeof(*has_back_edge));
      loop_end_at = malloc(blocks * sizeof(*loop_end_at));
      blocker_prefix = calloc(blocks + 1, sizeof(*blocker_prefix));
      if (!forward_preds_at || !has_back_edge || !loop_end_at ||
          !blocker_prefix) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         free(forward_preds_at);
         free(has_back_edge);
         free(loop_end_at);
         free(blocker_prefix);
         free(def_block);
         free(hoisted);
         lco_cfg_finish(&cfg);
         return false;
      }
      for (size_t b = 0; b < blocks; ++b) {
         loop_end_at[b] = (uint32_t)b;
         uint32_t succ[2] = { UINT32_MAX, UINT32_MAX };
         (void)lco_block_successors(program, b, succ);
         for (unsigned s = 0; s < 2; ++s) {
            const uint32_t target = succ[s];
            if (target == UINT32_MAX)
               continue;
            if (b < target) {
               ++forward_preds_at[target];
            } else {
               has_back_edge[target] = true;
               if ((uint32_t)b > loop_end_at[target])
                  loop_end_at[target] = (uint32_t)b;
            }
         }
         const struct lco_block *block = program->blocks[b];
         uint32_t blockers = blocker_prefix[b];
         for (size_t i = 0; i < block->instruction_count; ++i) {
            if (lco_load_hoist_blocker(block->instructions[i]->opcode)) {
               ++blockers;
               break;
            }
         }
         blocker_prefix[b + 1] = blockers;
      }
   }

   for (size_t h = 1; h < program->block_count; ++h) {
      if (!lco_block_falls_through(program->blocks[h - 1]))
         continue;

      /* The header must have exactly one forward predecessor and it must be
       * the fall-through block h-1: the loads are hoisted to the top of that
       * block, so any other path into the header would skip them. */
      size_t loop_end = h;
      if (precomputed) {
         if (forward_preds_at[h] != 1 || !has_back_edge[h])
            continue;
         /* Any store inside the loop (header through the back-edge block; the
          * exit blocks after the loop are fine) defeats hoisting. */
         loop_end = loop_end_at[h];
         if (blocker_prefix[loop_end + 1] > blocker_prefix[h])
            continue;
      } else {
         size_t forward_preds = 0;
         bool resolvable = true;
         for (size_t b = 0; b < h; ++b) {
            uint32_t succ[2];
            if (!lco_block_successors(program, b, succ)) {
               resolvable = false;
               break;
            }
            if (succ[0] == h || succ[1] == h)
               forward_preds++;
         }
         if (!resolvable || forward_preds != 1)
            continue;

         /* A back edge is a branch from a block at or after the header back to
          * the header itself. */
         bool back_edge = false;
         for (size_t b = h; b < program->block_count; ++b) {
            uint32_t succ[2];
            if (!lco_block_successors(program, b, succ)) {
               resolvable = false;
               break;
            }
            if (succ[0] == h || succ[1] == h) {
               back_edge = true;
               if (b > loop_end)
                  loop_end = b;
            }
         }
         if (!resolvable || !back_edge)
            continue;

         bool blocker = false;
         for (size_t b = h; b <= loop_end; ++b) {
            const struct lco_block *block = program->blocks[b];
            for (size_t i = 0; i < block->instruction_count; ++i) {
               if (lco_load_hoist_blocker(block->instructions[i]->opcode)) {
                  blocker = true;
                  break;
               }
            }
            if (blocker)
               break;
         }
         if (blocker)
            continue;
      }

      /* Dominator proof of the two block-order assumptions above. */
      if (!have_idom || !lco_cfg_dominates(&cfg, h - 1, h)) {
         if (lco_debug_enabled(LCO_DEBUG_HOIST))
            fprintf(stderr,
                    "loong: hoist skip bb%zu: preheader bb%zu does not"
                    " dominate%s\n",
                    h, h - 1, have_idom ? "" : " (no dominator tree)");
         continue;
      }
      bool loop_proven = true;
      for (size_t p = 0; p < program->block_count && loop_proven; ++p) {
         uint32_t pred_succ[2];
         if (!lco_block_successors(program, p, pred_succ)) {
            loop_proven = false;
            break;
         }
         if (pred_succ[0] != h && pred_succ[1] != h)
            continue;
         if (p == h - 1)
            continue;
         loop_proven = lco_cfg_dominates(&cfg, h, p);
      }
      if (!loop_proven) {
         if (lco_debug_enabled(LCO_DEBUG_HOIST))
            fprintf(stderr,
                    "loong: hoist skip bb%zu: a predecessor is not inside the"
                    " loop\n",
                    h);
         continue;
      }

      struct lco_block *header = program->blocks[h];
      struct lco_block *preheader = program->blocks[h - 1];

      /* Hoisted instructions collect in header order; the batch is spliced
       * to the top of the preheader in one shot so the loads keep their
       * order and precede the phi copies.  The reversed order wedges the gfx
       * ring. */
      struct lco_instr **batch = NULL;
      size_t batch_count = 0;
      size_t batch_capacity = 0;
      bool progress = true;
      while (progress) {
         progress = false;
         for (size_t i = 0; i < header->instruction_count; ++i) {
            struct lco_instr *instr = header->instructions[i];
            const enum lco_format format =
               lco_opcode_infos[instr->opcode].format;
            if (!lco_is_scalar_load(format))
               continue;

            bool invariant = true;
            for (unsigned s = 0; s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_CONSTANT ||
                   src.kind == LCO_INDEX_FIXED)
                  continue;
               if (src.kind == LCO_INDEX_TEMP) {
                  /* A temp this pass already hoisted is defined in the
                   * preheader and ordered before this load in the batch. */
                  if (hoisted[src.value] &&
                      def_block[src.value] == (unsigned)(h - 1))
                     continue;
                  /* Otherwise the source must be defined on every path into
                   * the preheader; a definition anywhere earlier in block
                   * order is not enough (it may not dominate).  The pass
                   * already built the CFG for the dominator proof, so reuse
                   * it instead of rebuilding one per queried source. */
                  const bool defined_on_entry =
                     cfg_built
                        ? lco_program_temp_defined_on_entry_cfg(
                             &cfg, program, src.value, h - 1)
                        : lco_program_temp_defined_on_entry(program, src.value,
                                                            h - 1);
                  if (def_block[src.value] < (unsigned)h && defined_on_entry)
                     continue;
               }
               invariant = false;
               break;
            }
            if (!invariant)
               continue;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind == LCO_INDEX_TEMP &&
                   def_block[def.value] != (unsigned)h) {
                  invariant = false;
                  break;
               }
            }
            if (!invariant)
               continue;

            if (!lco_batch_reserve(&batch, &batch_capacity,
                                   batch_count + 2) ||
                !lco_batch_reserve(&preheader->instructions,
                                   &preheader->instruction_capacity,
                                   preheader->instruction_count +
                                      batch_count + 2)) {
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               /* The batch has already been taken out of the header.  The
                * caller aborts the program on failure, but leaving those
                * instructions in no block would leak them and, if the error
                * is ever recovered, lose their definitions.  The header had
                * room for them before the take, so restoring cannot
                * allocate. */
               for (size_t k = 0; k < batch_count; ++k) {
                  LCO_ASSERT(header->instruction_count <
                             header->instruction_capacity);
                  header->instructions[header->instruction_count++] = batch[k];
               }
               free(batch);
               free(forward_preds_at);
               free(has_back_edge);
               free(loop_end_at);
               free(blocker_prefix);
               free(def_block);
               free(hoisted);
               if (cfg_built)
                  lco_cfg_finish(&cfg);
               return false;
            }
            struct lco_instr *moved = lco_block_take(header, i);
            batch[batch_count++] = moved;
            for (unsigned d = 0; d < moved->num_defs; ++d) {
               const struct lco_index def = moved->defs[d];
               if (def.kind == LCO_INDEX_TEMP) {
                  def_block[def.value] = (unsigned)(h - 1);
                  hoisted[def.value] = true;
               }
            }
            if (i < header->instruction_count &&
                header->instructions[i]->opcode == LCO_OPCODE_CHECK)
               batch[batch_count++] = lco_block_take(header, i);
            progress = true;
            break;
         }
      }

      if (batch_count) {
         /* The entry block has to keep its lane-mask capture first: the whole-
          * quad setup is "s_mov_b32 %saved, p0 / s_wqm_b32 p0, %saved" and
          * lco_validate.c requires those two instructions at indices 0 and 1.
          * A loop whose preheader is the entry block takes the hoisted loads
          * after that setup. */
         size_t at = 0;
         if (preheader == program->blocks[0]) {
            if (program->uses_wqm && preheader->instruction_count >= 2 &&
                preheader->instructions[0]->opcode == LCO_OPCODE_S_MOV_B32 &&
                preheader->instructions[1]->opcode == LCO_OPCODE_S_WQM_B32)
               at = 2;
            else if (preheader->instruction_count >= 1 &&
                     preheader->instructions[0]->is_entry_capture)
               at = 1;
         }
         memmove(&preheader->instructions[at + batch_count],
                 &preheader->instructions[at],
                 (preheader->instruction_count - at) *
                    sizeof(*preheader->instructions));
         memcpy(&preheader->instructions[at], batch,
                batch_count * sizeof(*batch));
         preheader->instruction_count += batch_count;
      }
      /* The batch is spliced and gone; the next round of the scan needs its
       * own array. */
      free(batch);
      batch = NULL;
      batch_count = 0;
      batch_capacity = 0;
   }

   if (cfg_built)
      lco_cfg_finish(&cfg);
   free(forward_preds_at);
   free(has_back_edge);
   free(loop_end_at);
   free(blocker_prefix);
   free(def_block);
   free(hoisted);
   return true;
}


/* Within one block a scalar constant-buffer load only has to be issued before
 * its first reader.  isel emits each uniform row where its NIR intrinsic sits,
 * so the loads cluster at the top of the block, and each definition holds an
 * aligned four-register SGPR group for the whole span up to its first use;
 * that fragments the scalar file until a load_s_buff_w4 cannot be placed.
 *
 * Shortening the live ranges by moving each load down to just before its
 * first reader inside the same block removes that pressure.  The move cannot
 * change the value read - the source is a constant buffer the shader never
 * writes - and the scan stops at any terminator, at any definition of the
 * load's own registers, and at any store, so the schedule stays legal.
 * Sinking is confined to one block, so a load the loop-hoisting pass placed
 * in a preheader stays out of its loop. */
static bool
lco_dag_pure_alu(enum lco_format format)
{
   switch (format) {
   case LCO_FORMAT_SOP1:
   case LCO_FORMAT_SOP2:
   case LCO_FORMAT_SOP3:
   case LCO_FORMAT_SOP_IMM_B32:
   case LCO_FORMAT_SOP_IMM_BINARY:
   case LCO_FORMAT_SOP_IMM_COMPARE:
      return true;
   default:
      return lco_format_is_lane_alu(format);
   }
}

/* An instruction the scheduler may move: pure ALU, no wait class and no
 * execution-mask operand.  Everything else is a barrier that splits the block
 * into independently schedulable runs, so a block that contains a load, a
 * check or a mask write still gets its straight-line ALU runs scheduled. */
static bool
lco_dag_schedulable(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!lco_dag_pure_alu(info->format) || info->wait_class != 0 ||
       info->lane_mask_clobber != LCO_LANE_MASK_CLOBBER_NONE)
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_LANE_MASK)
         return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].reg_class == LCO_REG_LANE_MASK)
         return false;
   return true;
}

static bool
lco_schedule_dag_program(struct lco_program *program)
{
   if (!lco_env_flag("LCO_DAG_SCHEDULE"))
      return true;
   const bool stats = lco_flag_value(LCO_FLAG_DAG_SCHEDULE_STATS) != NULL;
   unsigned scheduled_runs = 0, scheduled_instrs = 0;
   bool ok = true;
   for (size_t b = 0; b < program->block_count && ok; ++b) {
      struct lco_block *block = program->blocks[b];
      const size_t count = block->instruction_count;
      if (count < 3)
         continue;
      struct lco_dependency_dag dag;
      bool dag_built = false;
      size_t i = 0;
      while (i + 1 < count && ok) {
         if (!lco_dag_schedulable(block->instructions[i])) {
            ++i;
            continue;
         }
         size_t end = i;
         while (end + 1 < count &&
                lco_dag_schedulable(block->instructions[end]))
            ++end;
         const size_t run = end - i;
         if (run >= 3) {
            if (!dag_built) {
               if (!lco_dependency_dag_build(program, b, &dag)) {
                  ok = false;
                  break;
               }
               dag_built = true;
            }
            uint32_t *order = calloc(run, sizeof(*order));
            uint32_t *latency = calloc(count, sizeof(*latency));
            if (!order || !latency) {
               free(order);
               free(latency);
               ok = false;
               break;
            }
            for (size_t k = 0; k < count; ++k)
               latency[k] =
                  lco_dag_instruction_latency(block->instructions[k]);
            ok = lco_dependency_dag_schedule_range(
                    &dag, latency, (uint32_t)i, (uint32_t)run, order) &&
                 lco_dependency_dag_apply_order_range(
                    program, b, (uint32_t)i, (uint32_t)run, order);
            free(latency);
            free(order);
            ++scheduled_runs;
            scheduled_instrs += (unsigned)run;
         }
         i = end;
      }
      if (dag_built)
         lco_dependency_dag_finish(&dag);
   }
   if (stats)
      fprintf(stderr,
              "lco dag schedule: %u run(s), %u instruction(s) reordered\n",
              scheduled_runs, scheduled_instrs);
   return ok;
}
static bool
lco_sink_scalar_loads(struct lco_program *program)
{
   if (program->block_count == 0 || program->next_temp == 0)
      return true;

   unsigned *first_use = malloc(program->next_temp * sizeof(*first_use));
   /* Generation each first_use entry was written for: a block only invalidates
    * the entries it wrote, instead of resetting every temporary per block. */
   uint32_t *first_use_gen = calloc(program->next_temp, sizeof(*first_use_gen));
   if (!first_use || !first_use_gen) {
      free(first_use);
      free(first_use_gen);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   uint32_t gen = 0;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      if (block->instruction_count < 3)
         continue;

      ++gen;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind == LCO_INDEX_TEMP && src.value < program->next_temp &&
                first_use_gen[src.value] != gen) {
               first_use[src.value] = (unsigned)i;
               first_use_gen[src.value] = gen;
            }
         }
      }

      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         if (!lco_is_sinkable_instruction(instr))
            continue;
         if (!instr->num_defs || instr->num_defs > 8)
            continue;

         uint32_t defs[8];
         unsigned def_count = 0;
         bool all_temps = true;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            if (instr->defs[d].kind != LCO_INDEX_TEMP) {
               all_temps = false;
               break;
            }
            defs[def_count++] = instr->defs[d].value;
         }
         if (!all_temps)
            continue;

         /* The pair is the load and the check that waits on it; they move
          * together so the wait always follows its load.
          *
          * That is only safe while the check waits for *this* load alone.  A
          * block that issues several loads and then one check -- the uniform
          * prologue of every fragment shader does exactly that -- has a single
          * wait covering all of them, so dragging it away with the last load
          * leaves the earlier consumers reading their SGPRs before any wait.
          * When an earlier wait-class instruction sits between the previous
          * check and this load, the check is shared: keep the load in place
          * and let the `check` stop rule below hold it there. */
         size_t pair = 1;
         if (i + 1 < block->instruction_count &&
             block->instructions[i + 1]->opcode == LCO_OPCODE_CHECK) {
            pair = 2;
            for (size_t j = i; j-- > 0;) {
               const struct lco_instr *earlier = block->instructions[j];
               if (earlier->opcode == LCO_OPCODE_CHECK)
                  break;
               if (lco_opcode_infos[earlier->opcode].wait_class !=
                   LCO_WAIT_NONE) {
                  pair = 1;
                  break;
               }
            }
         }

         /* Sink only to a reader in this block; a use in another block keeps
          * the load where the loop-hoisting pass put it. */
         unsigned target = UINT32_MAX;
         for (unsigned d = 0; d < def_count; ++d) {
            if (first_use_gen[defs[d]] == gen &&
                first_use[defs[d]] < target)
               target = first_use[defs[d]];
         }
         if (target == UINT32_MAX || target < (unsigned)(i + pair))
            continue;

         size_t p = i + pair;
         while (p < target) {
            const struct lco_instr *other = block->instructions[p];
            if (other->opcode == LCO_OPCODE_B ||
                other->opcode == LCO_OPCODE_EXIT ||
                /* A check below the load can be the wait that makes its
                 * result ready: lco_defer_checks() is allowed to rotate that
                 * wait past independent instructions, so it is not always
                 * adjacent and the pair above then moves the load alone, which
                 * would leave the reader computing an address from an
                 * unfinished value.  So a check stops a load that travels
                 * alone.  When the adjacent check travels with the pair, that
                 * wait is ours, another check below only waits for the loads
                 * issued before it, and the pair may step over it; stopping at
                 * every foreign check keeps every scalar load live at once and
                 * exhausts the SGPR file. */
                ((pair != 2) && other->opcode == LCO_OPCODE_CHECK) ||
                lco_load_hoist_blocker(other->opcode))
               break;
            bool reader = false, definition = false;
            for (unsigned s = 0; s < other->num_srcs && !reader; ++s) {
               const struct lco_index src = other->srcs[s];
               if (src.kind != LCO_INDEX_TEMP)
                  continue;
               for (unsigned d = 0; d < def_count; ++d)
                  if (src.value == defs[d])
                     reader = true;
            }
            if (reader)
               break;
            for (unsigned d = 0; d < other->num_defs && !definition; ++d) {
               const struct lco_index def = other->defs[d];
               if (def.kind != LCO_INDEX_TEMP)
                  continue;
               for (unsigned k = 0; k < def_count && !definition; ++k)
                  if (def.value == defs[k])
                     definition = true;
               for (unsigned s = 0; s < instr->num_srcs && !definition; ++s) {
                  const struct lco_index src = instr->srcs[s];
                  if (src.kind == LCO_INDEX_TEMP && src.value == def.value)
                     definition = true;
               }
            }
            if (definition)
               break;
            ++p;
         }

         if (p <= i + pair)
            continue;

         /* Left-rotate [i, p) by pair: the crossed instructions keep their
          * order ahead of the load, and the load lands immediately before
          * its first reader. */
         struct lco_instr *moved[2];
         memcpy(moved, &block->instructions[i], pair * sizeof(*moved));
         memmove(&block->instructions[i], &block->instructions[i + pair],
                 (p - (i + pair)) * sizeof(*block->instructions));
         memcpy(&block->instructions[p - pair], moved, pair * sizeof(*moved));
      }
   }

   free(first_use);
   free(first_use_gen);
   return true;
}


/* Memory families a store and a later load of the same wave can collide in.
 * The hardware orders neither: a store is outstanding work, and only a check
 * that names the family drains it - the domain bits carry the vector-store
 * class separately from the vector-memory class. */
static bool
lco_format_is_vector_store(enum lco_format format)
{
   return format == LCO_FORMAT_STORE_V_FLAT ||
          format == LCO_FORMAT_STORE_V_BUFF ||
          format == LCO_FORMAT_STORE_V_BUFF_BL ||
          format == LCO_FORMAT_STORE_V_BUFF_SUBWORD;
}

static bool
lco_format_is_vector_load(enum lco_format format)
{
   return format == LCO_FORMAT_LOAD_V_BUFF ||
          format == LCO_FORMAT_LOAD_V_BUFF_SUBWORD ||
          format == LCO_FORMAT_LOAD_V_BUFF_FMTDESC ||
          format == LCO_FORMAT_LOAD_V_FLAT ||
          format == LCO_FORMAT_ATOMIC_V_BUFF ||
          format == LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP ||
          format == LCO_FORMAT_ATOMIC_V_BUFF_WIDE ||
          format == LCO_FORMAT_ATOMIC_V_BUFF_CMPSWAP_WIDE ||
          format == LCO_FORMAT_ATOMIC_V_FLAT ||
          format == LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP ||
          format == LCO_FORMAT_ATOMIC_V_FLAT_WIDE ||
          format == LCO_FORMAT_ATOMIC_V_FLAT_CMPSWAP_WIDE;
}

static bool
lco_format_is_shared_memory(enum lco_format format)
{
   return format == LCO_FORMAT_SM_MEM || format == LCO_FORMAT_SM_ATOMIC ||
          format == LCO_FORMAT_SM_ATOMIC_CMPSWAP;
}

/* Name an operand for a hazard report.  After allocation every operand is a
 * fixed register, and "t%u" would name the wrong thing there. */
static void
lco_hazard_name(char *buffer, size_t size, struct lco_index index)
{
   const char *prefix = index.reg_class == LCO_REG_VGPR   ? "v"
                        : index.reg_class == LCO_REG_SGPR ? "s"
                                                          : "p";
   if (index.kind == LCO_INDEX_TEMP)
      snprintf(buffer, size, "t%u", index.value);
   else if (index.reg_class == LCO_REG_LANE_MASK)
      snprintf(buffer, size, "m%u", index.value);
   else
      snprintf(buffer, size, "%s%u", prefix, index.value);
}

bool
lco_verify_hazard_waits(struct lco_program *program, char *error,
                        size_t error_size)
{
   /* Not "no temporaries": after allocation every operand is a fixed register
    * and a shader can end up with none of its original temporaries left in the
    * final code.  This verifier sits after regalloc, so a scan that only
    * understood temporaries would verify nothing. */
   if (!program)
      return true;

   const unsigned value_slots = lco_program_value_slots(program);
   bool *pending = calloc(value_slots, sizeof(*pending));
   /* Optional diagnostic: which instruction set each pending flag.  The report
    * names the temporary and the reader; without the setter it cannot tell
    * whether the flagged load is the one next to the reader or another
    * definition of the same temporary. */
   size_t *pending_at = lco_flag_value(LCO_FLAG_IR_SPILL_STATS)
                           ? calloc(value_slots, sizeof(*pending_at))
                           : NULL;
   if (!pending)
      return false;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      memset(pending, 0, value_slots * sizeof(*pending));
      if (pending_at)
         memset(pending_at, 0, value_slots * sizeof(*pending_at));
      /* A store leaves its family outstanding until a check drains it.  A
       * reload's own check covers the load, not the store, so without this
       * rule the load reads the slot's previous contents. */
      bool vector_store_pending = false;
      bool shared_store_pending = false;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
         if (instr->opcode == LCO_OPCODE_CHECK) {
            memset(pending, 0, value_slots * sizeof(*pending));
            if (pending_at)
               memset(pending_at, 0, value_slots * sizeof(*pending_at));
            vector_store_pending = false;
            shared_store_pending = false;
            continue;
         }
         {
            /* The format says which family an access belongs to, not which
             * direction it goes: store_sm_b32 and load_sm_b32 share
             * LCO_FORMAT_SM_MEM, and the vector store shares the buffer
             * family with its load.  The direction comes from the opcode name,
             * the same spelling the wait-class table is derived from. */
            const bool is_store = strncmp(info->name, "store_", 6) == 0;
            const bool is_load = strncmp(info->name, "load_", 5) == 0 ||
                                 strncmp(info->name, "atomic_", 7) == 0;
            const bool vector_store = lco_format_is_vector_store(info->format);
            const bool vector_load = lco_format_is_vector_load(info->format);
            const bool shared = lco_format_is_shared_memory(info->format);
            if (is_load && ((vector_load && vector_store_pending) ||
                            (shared && shared_store_pending))) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "A5 hazard: %s reads memory another store has not"
                           " drained (block %zu, instr %zu)%s",
                           info->name, b, i,
                           vector_load ? ", a vector store is still in flight"
                                       : ", a shared-memory store is still in"
                                         " flight");
               free(pending_at);
               free(pending);
               return false;
            }
            if (is_store) {
               if (vector_store)
                  vector_store_pending = true;
               if (shared)
                  shared_store_pending = true;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            /* Every class: the wait class is a property of the producer, not
             * of the destination file, so a scalar load's result is guarded
             * like any other. */
            const int slot = lco_index_value_slot(src, program->next_temp);
            if (slot >= 0 && pending[slot]) {
               if (error && error_size) {
                  char name[16];
                  lco_hazard_name(name, sizeof(name), src);
                  snprintf(error, error_size,
                           "A5 hazard: %s reads %s before its wait (set at "
                           "instr %zu of block %zu, reading at instr %zu)",
                           info->name, name,
                           pending_at ? pending_at[slot] : 0, b, i);
               }
               free(pending_at);
               free(pending);
               return false;
            }
         }
         /* A definition replaces whatever the location held.  This matters
          * after allocation, where the allocator reuses a register for a new
          * value: without the kill a stale pending bit would make an unrelated
          * reader look like a hazard, and the analysis would be useless exactly
          * where it now runs. */
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const int slot =
               lco_index_value_slot(instr->defs[d], program->next_temp);
            if (slot < 0)
               continue;
            if (info->wait_class != LCO_WAIT_NONE) {
               pending[slot] = true;
               if (pending_at)
                  pending_at[slot] = i;
            } else {
               pending[slot] = false;
            }
         }
      }
   }

   free(pending_at);
   free(pending);
   return true;
}


/* LCO_SCHEDULE_ILP: reorder independent lane-ALU work within a block.  An
 * instruction is movable only when it is lane-ALU with SSA-temporary
 * destinations and no fixed-register sources; those have no side effects, so
 * a topological reorder cannot change a value.  It bubbles up across
 * preceding movable instructions that do not define any of its sources, which
 * exposes the independent chain earlier without touching memory, check,
 * branch or fixed-register order. */
static bool
lco_instr_is_free_lane_alu(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if (!lco_format_is_lane_alu_table[info->format])
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].kind != LCO_INDEX_TEMP)
         return false;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind == LCO_INDEX_FIXED)
         return false;
   return true;
}


static bool
lco_index_same(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.value == b.value &&
          a.reg_class == b.reg_class;
}


/* True when moving \p instr past \p other could change a value.  The IR is
 * de-SSA - a temporary may be redefined - so all three directions matter:
 * instr reads what other defines (RAW), other reads what instr defines (WAR),
 * and the two define the same temporary (WAW). */
static bool
lco_instr_conflicts(const struct lco_instr *instr,
                    const struct lco_instr *other)
{
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      for (unsigned d = 0; d < other->num_defs; ++d)
         if (lco_index_same(instr->srcs[s], other->defs[d]))
            return true;
   for (unsigned s = 0; s < other->num_srcs; ++s)
      for (unsigned d = 0; d < instr->num_defs; ++d)
         if (lco_index_same(other->srcs[s], instr->defs[d]))
            return true;
   for (unsigned a = 0; a < instr->num_defs; ++a)
      for (unsigned b = 0; b < other->num_defs; ++b)
         if (lco_index_same(instr->defs[a], other->defs[b]))
            return true;
   return false;
}


/* Add one to the live count of a temporary's class over [start, end]. */
static void
lco_ilp_add_live(uint8_t temp_class, int *live_sgpr, int *live_vgpr,
                 size_t start, size_t end)
{
   int *live = temp_class == LCO_REG_SGPR ? live_sgpr : live_vgpr;
   live[start] += 1;
   live[end + 1] -= 1;
}


/* Reorder independent lane-ALU work within a block.  See the comment on
 * lco_instr_is_free_lane_alu for what is movable.
 *
 * The reorder is latency-priority: the higher-latency class is bubbled up first
 * so its result is in flight while the lower-latency work runs.  The classes
 * are the relative ranks in lco_opcode_infos.latency_class; every movable
 * lane-ALU op is class 1 or 2.
 *
 * Pressure model: hoisting a definition lengthens its live range across the
 * crossed instructions.  The per-class live count over the block is computed
 * once, and a move stops before the crossed region would push either class past
 * its register file (LCO_ABI_ORDINARY_SGPR_COUNT / LCO_ABI_VISIBLE_VGPR_COUNT).
 * An independent lane-ALU chain legitimately needs a few extra live registers,
 * so blocking every increase of the block's own peak would remove the reorder
 * entirely.
 *
 * The guard tests the MAXIMUM live count over the crossed region, not what
 * crossing adds, so it does not bound the walk: a long dependency chain
 * leaves one permanently-live result per chain and keeps that maximum low
 * across the whole block.  The walk is therefore capped at a window: this pass
 * reorders work so a result is in flight before its use, and an instruction
 * that has to come forward more than a couple of dozen positions is unrelated
 * work rather than work the use is waiting on. */
#define LCO_ILP_MAX_BUBBLE 32
static bool
lco_schedule_ilp(struct lco_program *program)
{
   const uint32_t temps = program->next_temp;
   size_t max_instrs = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const size_t count = program->blocks[b]->instruction_count;
      if (count > max_instrs)
         max_instrs = count;
   }

   const size_t slots = temps ? temps : 1;
   uint32_t *first_def = malloc(slots * sizeof(*first_def));
   uint32_t *last_use = malloc(slots * sizeof(*last_use));
   uint32_t *first_gen = calloc(slots, sizeof(*first_gen));
   uint32_t *last_gen = calloc(slots, sizeof(*last_gen));
   uint32_t *seen_gen = calloc(slots, sizeof(*seen_gen));
   uint8_t *temp_class = calloc(slots, sizeof(*temp_class));
   int *live_sgpr = calloc(max_instrs + 2, sizeof(*live_sgpr));
   int *live_vgpr = calloc(max_instrs + 2, sizeof(*live_vgpr));
   /* Movability per position.  It travels with the instruction on a move, so
    * the inner bubble loop never has to re-derive it. */
   uint8_t *is_free = calloc(max_instrs ? max_instrs : 1, sizeof(*is_free));
   if (!first_def || !last_use || !first_gen || !last_gen || !seen_gen ||
       !temp_class || !live_sgpr || !live_vgpr || !is_free) {
      free(first_def);
      free(last_use);
      free(first_gen);
      free(last_gen);
      free(seen_gen);
      free(temp_class);
      free(live_sgpr);
      free(live_vgpr);
      free(is_free);
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }
   uint32_t gen = 0;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      const size_t count = block->instruction_count;
      if (count < 2)
         continue;
      ++gen;

      /* Per-temporary first definition and last use in this block. */
      for (size_t i = 0; i < count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         is_free[i] = lco_instr_is_free_lane_alu(instr);
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind != LCO_INDEX_TEMP || def.value >= temps)
               continue;
            temp_class[def.value] = def.reg_class;
            if (first_gen[def.value] != gen) {
               first_def[def.value] = (uint32_t)i;
               first_gen[def.value] = gen;
            }
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_TEMP || src.value >= temps)
               continue;
            temp_class[src.value] = src.reg_class;
            last_use[src.value] = (uint32_t)i;
            last_gen[src.value] = gen;
         }
      }

      /* Per-class live count over the block: a definition contributes from its
       * first definition to its last use, a value read with no in-block
       * definition is live from entry.  The register file sizes are the budget
       * a move may not push a class past. */
      for (size_t j = 0; j <= count + 1; ++j) {
         live_sgpr[j] = 0;
         live_vgpr[j] = 0;
      }
      for (size_t i = 0; i < count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index index = instr->defs[d];
            if (index.kind != LCO_INDEX_TEMP || index.value >= temps ||
                seen_gen[index.value] == gen)
               continue;
            seen_gen[index.value] = gen;
            const size_t start =
               first_gen[index.value] == gen ? first_def[index.value] : 0;
            const size_t end = last_gen[index.value] == gen
                                  ? last_use[index.value]
                                  : count - 1;
            if (end >= start)
               lco_ilp_add_live(temp_class[index.value], live_sgpr, live_vgpr,
                                start, end);
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index index = instr->srcs[s];
            if (index.kind != LCO_INDEX_TEMP || index.value >= temps ||
                seen_gen[index.value] == gen)
               continue;
            seen_gen[index.value] = gen;
            const size_t start =
               first_gen[index.value] == gen ? first_def[index.value] : 0;
            const size_t end = last_gen[index.value] == gen
                                  ? last_use[index.value]
                                  : count - 1;
            if (end >= start)
               lco_ilp_add_live(temp_class[index.value], live_sgpr, live_vgpr,
                                start, end);
         }
      }
      for (size_t j = 1; j < count; ++j) {
         live_sgpr[j] += live_sgpr[j - 1];
         live_vgpr[j] += live_vgpr[j - 1];
      }

      for (int pass = 2; pass >= 1; --pass) {
         for (size_t i = 1; i < count; ++i) {
            struct lco_instr *instr = block->instructions[i];
            if (!is_free[i] ||
                lco_opcode_infos[instr->opcode].latency_class !=
                   (unsigned)pass)
               continue;
            const uint8_t instr_free = is_free[i];

            /* Definitions that start at i are the ones whose live range the
             * move extends. */
            unsigned added_sgpr = 0, added_vgpr = 0;
            for (unsigned d = 0; d < instr->num_defs; ++d) {
               const struct lco_index def = instr->defs[d];
               if (def.kind != LCO_INDEX_TEMP || def.value >= temps ||
                   first_gen[def.value] != gen || first_def[def.value] != i)
                  continue;
               if (def.reg_class == LCO_REG_SGPR)
                  ++added_sgpr;
               else
                  ++added_vgpr;
            }

            size_t p = i;
            unsigned region_sgpr = 0, region_vgpr = 0;
            unsigned crossed = 0;
            while (p > 0 && is_free[p - 1] &&
                   crossed < LCO_ILP_MAX_BUBBLE) {
               const struct lco_instr *prev = block->instructions[p - 1];
               if (lco_instr_conflicts(instr, prev))
                  break;
               /* Never let a lower class overtake a higher one: the two
                * passes would otherwise undo each other's priority. */
               if (lco_opcode_infos[prev->opcode].latency_class >
                   (unsigned)pass)
                  break;
               --p;
               ++crossed;
               if (live_sgpr[p] > (int)region_sgpr)
                  region_sgpr = (unsigned)live_sgpr[p];
               if (live_vgpr[p] > (int)region_vgpr)
                  region_vgpr = (unsigned)live_vgpr[p];
               if (region_sgpr + added_sgpr > LCO_ABI_ORDINARY_SGPR_COUNT ||
                   region_vgpr + added_vgpr > LCO_ABI_VISIBLE_VGPR_COUNT) {
                  ++p;
                  break;
               }
            }
            if (p == i)
               continue;
            memmove(&block->instructions[p + 1], &block->instructions[p],
                    (i - p) * sizeof(*block->instructions));
            memmove(&is_free[p + 1], &is_free[p], (i - p) * sizeof(*is_free));
            block->instructions[p] = instr;
            is_free[p] = instr_free;
         }
      }
   }

   free(first_def);
   free(last_use);
   free(first_gen);
   free(last_gen);
   free(seen_gen);
   free(temp_class);
   free(live_sgpr);
   free(live_vgpr);
   free(is_free);
   return true;
}


static unsigned
count_checks(const struct lco_program *program)
{
   unsigned n = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (block->instructions[i]->opcode == LCO_OPCODE_CHECK)
            ++n;
   }
   return n;
}

enum lco_status
lco_schedule_program(struct lco_program *program)
{
   if (!program)
      return LCO_ERROR_INVALID_ARGUMENT;
   const bool stats = lco_flag_value(LCO_FLAG_WAITCNT_STATS) != NULL;
   const unsigned checks_before = stats ? count_checks(program) : 0;
   /* The dependency order of the emitted IR is otherwise correct; the first
    * transform shortens scalar-load live ranges, which removes the SGPR-file
    * pressure that blocks RA.  There is no NOP/delay pass: LG200 has no branch
    * delay slot and no fixed NOPs after a branch (LCO_QUIRK_NO_DELAY_SLOTS). */
   if (!lco_flag_value(LCO_FLAG_NO_SINK_LOADS) &&
       !lco_sink_scalar_loads(program))
      return LCO_ERROR_OUT_OF_MEMORY;
   if (lco_flag_value(LCO_FLAG_SCHEDULE_ILP) && !lco_schedule_ilp(program))
      return LCO_ERROR_OUT_OF_MEMORY;
   if (!lco_schedule_dag_program(program))
      return LCO_ERROR_OUT_OF_MEMORY;
   if (stats)
      fprintf(stderr, "schedule: checks %u -> %u%c", checks_before,
              count_checks(program), 10);
   return LCO_SUCCESS;
}

