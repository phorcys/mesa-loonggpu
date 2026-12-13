/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_cfg.h"
#include "lco_dag.h"
#include "lco_debug.h"
#include "lco_flags.h"
#include "lco_effects.h"
#include "lco_liveness.h"
#include "lco_passes.h"
#include "lco_pack.h"
#include "lco_ra_internal.h"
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
   return !lco_opcode_infos[last->opcode].is_terminator;
}


static bool
lco_is_scalar_load(enum lco_format format)
{
   return format == LCO_FORMAT_LOAD_S_FLAT_W4 ||
          format == LCO_FORMAT_LOAD_S_FLAT_W8 ||
          format == LCO_FORMAT_LOAD_S_BUFF;
}

static bool
lco_is_descriptor_base_copy(const struct lco_block *block, size_t i)
{
   const struct lco_instr *copy = block->instructions[i];
   if (copy->opcode != LCO_OPCODE_P_PARALLELCOPY_S2 ||
       i + 1 == block->instruction_count)
      return false;

   const struct lco_instr *load = block->instructions[i + 1];
   const enum lco_format format = lco_opcode_infos[load->opcode].format;
   return load->is_invariant_load && format == LCO_FORMAT_LOAD_S_FLAT_W4 &&
          copy->defs[0].kind == LCO_INDEX_TEMP &&
          copy->defs[1].kind == LCO_INDEX_TEMP &&
          load->srcs[0].kind == LCO_INDEX_TEMP &&
          load->srcs[1].kind == LCO_INDEX_TEMP &&
          copy->defs[0].value == load->srcs[0].value &&
          copy->defs[1].value == load->srcs[1].value;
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


/* A vector load that may be sunk to its first reader.
 *
 * The same argument as for a scalar load, one register per load: isel places a
 * vector load where it can issue earliest, which is right for latency and wrong
 * for pressure - a block whose results are all consumed after a long
 * straight-line run keeps a VGPR live for each of them across the whole run.
 * Sinking a load to just before its first reader shortens that range to
 * nothing, at the cost of one check per moved load (the wait model requires a
 * check between a load and its reader; the late placement then coalesces
 * adjacent checks).
 *
 * Atomics and format-converting loads are deliberately excluded: an atomic has
 * side effects, so its order is part of the program, and LOAD_V_BUFF_FMTDESC
 * lowers to a conversion whose scheduler placement was measured to matter for
 * the vertex fetch path. */
static bool
lco_is_sinkable_vector_load(enum lco_format format)
{
   if (!lco_flag_value(LCO_FLAG_SINK_VECTOR_LOADS))
      return false;
   switch (format) {
   case LCO_FORMAT_LOAD_V_BUFF:
   case LCO_FORMAT_LOAD_V_BUFF_SUBWORD:
   case LCO_FORMAT_LOAD_V_FLAT:
      return true;
   default:
      return false;
   }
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
   if (lco_is_sinkable_load(info->format) ||
       lco_is_sinkable_vector_load(info->format))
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
lco_load_hoist_blocker(const struct lco_instr *instr)
{
   const enum lco_opcode opcode = instr->opcode;
   const struct lco_opcode_info *info = &lco_opcode_infos[opcode];
   return instr->is_memory_fence || opcode == LCO_OPCODE_CHECK || opcode == LCO_OPCODE_BARRIER ||
          (info->mem_kind & LCO_MEM_WRITE) || info->stream_effect == LCO_STREAM_STAGE_IO;
}

/* Does the region [first, last] define this fixed register?
 *
 * A scalar load may only leave a loop when every fixed register it reads
 * still holds the value the preheader saw.  The first version of this pass
 * skipped every fixed source on the grounds that a fixed register is not a
 * temporary, which is true of the kernarg base a descriptor load reads and
 * false of anything the loop itself writes. */
static bool
lco_region_writes_fixed(const struct lco_program *program, size_t first,
                        size_t last, struct lco_index reg)
{
   if (reg.kind != LCO_INDEX_FIXED)
      return false;
   for (size_t b = first; b <= last && b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const struct lco_index def = instr->defs[d];
            if (def.kind == LCO_INDEX_FIXED && def.reg_class == reg.reg_class &&
                def.value == reg.value)
               return true;
         }
      }
   }
   return false;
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
 * contains no ordering point. Final physical placement waits for each use. */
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
            if (lco_load_hoist_blocker(block->instructions[i])) {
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
       * the fall-through block h-1: the preheader always enters the loop, and
       * every path into the header must execute its hoisted loads. */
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
               if (lco_load_hoist_blocker(block->instructions[i])) {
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
                    "lco: hoist skip bb%zu: preheader bb%zu does not"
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
                    "lco: hoist skip bb%zu: a predecessor is not inside the"
                    " loop\n",
                    h);
         continue;
      }

      struct lco_block *header = program->blocks[h];
      struct lco_block *preheader = program->blocks[h - 1];

      /* Preserve header order so hoisted descriptor loads still precede the
       * instructions that use them. */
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
            if (!lco_is_scalar_load(format) &&
                !lco_is_descriptor_base_copy(header, i))
               continue;

            bool invariant = true;
            const size_t region_end = loop_end;
            /* The load executes only on the lanes its gate selects.  Leaving
             * the loop keeps that only when the gate cannot be recomputed
             * inside it; an unproven gate would run the load on the
             * preheader's mask instead. */
            if (instr->gate.kind == LCO_INDEX_TEMP) {
               if (!(hoisted[instr->gate.value] &&
                     def_block[instr->gate.value] == (unsigned)(h - 1)) &&
                   !(cfg_built ? lco_program_temp_defined_on_entry_cfg(
                                    &cfg, program, instr->gate.value, h - 1)
                               : lco_program_temp_defined_on_entry(
                                    program, instr->gate.value, h - 1)))
                  invariant = false;
            } else if (lco_region_writes_fixed(program, h, region_end,
                                               instr->gate)) {
               invariant = false;
            }
            for (unsigned s = 0; invariant && s < instr->num_srcs; ++s) {
               const struct lco_index src = instr->srcs[s];
               if (src.kind == LCO_INDEX_CONSTANT)
                  continue;
               if (src.kind == LCO_INDEX_FIXED) {
                  if (lco_region_writes_fixed(program, h, region_end, src))
                     invariant = false;
                  continue;
               }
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
                                   batch_count + 1) ||
                !lco_batch_reserve(&preheader->instructions,
                                   &preheader->instruction_capacity,
                                   preheader->instruction_count +
                                      batch_count + 1)) {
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
            progress = true;
            break;
         }
      }

      if (batch_count) {
         /* Appending at the fall-through edge preserves the ordering of every
          * fence and address definition executed before loop entry. */
         memcpy(preheader->instructions + preheader->instruction_count, batch,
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
lco_dag_schedulable(const struct lco_program *program, const struct lco_block *block, size_t i)
{
   const struct lco_instr *instr = block->instructions[i];
   if (lco_instr_in_schedule_bundle(program, block, i))
      return false;
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   /* A block terminator never moves.  czb/cb report a branch format, and the
    * pure-ALU test below is about the operand shape, so without this check the
    * pressure pass treated a conditional branch as ordinary straight-line work
    * and could reorder it out of the end of the block - caught by the driver's
    * formatted-storage tests (mesa:loongvk_tests: "czb is not last in block 0"),
    * which only validate on the driver path. */
   /* Destructive instructions tie the destination to a source at RA.
    * Keep that placement boundary along with the explicit bundle boundaries. */
   if (lco_instr_has_external_effect(instr) || info->is_pseudo ||
       info->two_address_src >= 0)
      return false;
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

bool
lco_sink_loads(struct lco_program *program)
{
   if (!program || lco_flag_value(LCO_FLAG_NO_SINK_LOADS))
      return true;
   if (program->block_count == 0 || program->next_temp == 0)
      return true;

   /* Record whether a temporary has a reader in the current block. Reader
    * positions cannot be cached: each rotation changes
    * the positions of instructions that earlier loads will cross. */
   uint32_t *use_gen = calloc(program->next_temp, sizeof(*use_gen));
   if (!use_gen) {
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
            if (src.kind == LCO_INDEX_TEMP && src.value < program->next_temp)
               use_gen[src.value] = gen;
         }
      }

      for (size_t i = block->instruction_count; i-- > 0;) {
         struct lco_instr *instr = block->instructions[i];
         if (!lco_is_sinkable_instruction(instr) || lco_instr_in_schedule_bundle(program, block, i))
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

         /* Sink only to a reader in this block; a use in another block keeps
          * the load where the loop-hoisting pass put it. */
         bool local_reader = false;
         for (unsigned d = 0; d < def_count; ++d)
            local_reader |= use_gen[defs[d]] == gen;
         if (!local_reader)
            continue;

         /* Scalar row loads have no predicate operands: the temporary mask
          * clobbered by texture/buffer accesses does not order them. Explicit
          * mask writes, control flow and memory writes remain boundaries. */
         size_t p = i + 1;
         const bool scalar_load = lco_is_sinkable_load(lco_opcode_infos[instr->opcode].format);
         while (p < block->instruction_count) {
            const struct lco_instr *other = block->instructions[p];
            if (lco_instr_in_schedule_bundle(program, block, p) ||
                lco_opcode_infos[other->opcode].is_terminator ||
                (!scalar_load &&
                 lco_opcode_infos[other->opcode].lane_mask_clobber !=
                    LCO_LANE_MASK_CLOBBER_NONE) ||
                lco_load_hoist_blocker(other))
               break;
            bool mask_write = false;
            for (unsigned d = 0; d < other->num_defs; ++d)
               mask_write |= other->defs[d].kind == LCO_INDEX_FIXED &&
                             other->defs[d].reg_class == LCO_REG_LANE_MASK;
            if (mask_write)
               break;
            if (lco_registers_conflict(instr, other))
               break;
            ++p;
         }

         if (p > i + 1) {
            memmove(&block->instructions[i], &block->instructions[i + 1],
                    (p - i - 1) * sizeof(*block->instructions));
            block->instructions[p - 1] = instr;
         }
      }
   }

   free(use_gen);
   return true;
}


/* Scratch for the pressure model: one allocation for the whole pass.
 *
 * Both arrays are indexed by temporary and by instruction, so they are sized
 * once by the program's counts.  Allocating per measurement would be one
 * allocation per straight-line stretch of every block, and the driver's
 * allocation-failure injection (test_streamout_oom_cleanup) samples the
 * allocations the pipeline makes by index: a pass that allocates a thousand
 * times both costs time and moves the sample.  Every NULL is reported, never
 * ignored - a measurement that silently returns zero would make the
 * "only if better" test below accept a reorder nobody measured. */
struct lco_pressure_scratch {
   uint32_t *first_def;
   uint32_t *last_use;
   int *live_sgpr;
   int *live_vgpr;
   /* Note: this struct deliberately allocates nothing more than the arrays
    * below.  The pass OOM-injection test (test_select_oom_cleanup_phi) samples
    * the allocations the pipeline makes by index, so an extra array here rewrites
    * that sample - a stamp/touched pair added for speed had to be reverted for
    * exactly that reason.  Speed comes from the block cap instead. */
   size_t temps;
};

static void
lco_pressure_scratch_finish(struct lco_pressure_scratch *scratch);

static bool
lco_pressure_scratch_init(struct lco_pressure_scratch *scratch, size_t temps,
                          size_t live_capacity)
{
   memset(scratch, 0, sizeof(*scratch));
   if (temps)
      scratch->first_def = malloc(temps * sizeof(*scratch->first_def));
   if (temps)
      scratch->last_use = calloc(temps, sizeof(*scratch->last_use));
   if (live_capacity)
      scratch->live_sgpr = calloc(live_capacity + 1, sizeof(int));
   if (live_capacity)
      scratch->live_vgpr = calloc(live_capacity + 1, sizeof(int));
   scratch->temps = temps;
   const bool ok = (!temps || (scratch->first_def && scratch->last_use)) &&
                   (!live_capacity ||
                    (scratch->live_sgpr && scratch->live_vgpr));
   if (!ok)
      lco_pressure_scratch_finish(scratch);
   return ok;
}

static void
lco_pressure_scratch_finish(struct lco_pressure_scratch *scratch)
{
   free(scratch->first_def);
   free(scratch->last_use);
   free(scratch->live_sgpr);
   free(scratch->live_vgpr);
   memset(scratch, 0, sizeof(*scratch));
}

struct lco_run_pressure {
   unsigned sgpr_peak, vgpr_peak;
   uint64_t sgpr_live_slots, vgpr_live_slots;
};

/* Compare per-file block pressure, including definitions with no local read
 * and values live across the CFG. Intervals include the defining instruction. */
static struct lco_run_pressure
lco_schedule_pressure(const struct lco_liveness *live, const struct lco_block *block,
                      size_t first, size_t end, struct lco_pressure_scratch *scratch)
{
   struct lco_run_pressure pressure = {0};
   const size_t count = block->instruction_count;
   if (!count || !scratch->temps)
      return pressure;

   memset(scratch->live_sgpr, 0, (count + 1) * sizeof(*scratch->live_sgpr));
   memset(scratch->live_vgpr, 0, (count + 1) * sizeof(*scratch->live_vgpr));
   memset(scratch->last_use, 0, scratch->temps * sizeof(*scratch->last_use));
   for (uint32_t t = 0; t < scratch->temps; ++t)
      scratch->first_def[t] = UINT32_MAX;

   for (size_t i = 0; i < count; ++i) {
      const struct lco_instr *instr = block->instructions[i];
      for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
         const struct lco_index def = lco_instr_write_operand(instr, d);
         if (def.kind != LCO_INDEX_TEMP || def.value >= scratch->temps)
            continue;
         if (scratch->first_def[def.value] == UINT32_MAX)
            scratch->first_def[def.value] = i;
         scratch->last_use[def.value] = i + 1;
      }
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         if (instr->srcs[s].kind == LCO_INDEX_TEMP && instr->srcs[s].value < scratch->temps)
            scratch->last_use[instr->srcs[s].value] = i + 1;
      if (instr->gate.kind == LCO_INDEX_TEMP && instr->gate.value < scratch->temps)
         scratch->last_use[instr->gate.value] = i + 1;
   }
   for (uint32_t t = 0; t < scratch->temps; ++t) {
      const bool live_out = lco_liveness_live_out(live, block->index, t);
      if (!scratch->last_use[t] && !live_out)
         continue;
      const size_t start = scratch->first_def[t] == UINT32_MAX ||
                           lco_liveness_live_in(live, block->index, t)
                              ? 0 : scratch->first_def[t];
      const size_t end = live_out ? count : scratch->last_use[t];
      int *demand;
      switch (live->temp_class[t]) {
      case LCO_REG_VGPR: demand = scratch->live_vgpr; break;
      case LCO_REG_SGPR: demand = scratch->live_sgpr; break;
      default: continue;
      }
      ++demand[start];
      --demand[end];
   }
   int running_sgpr = 0, running_vgpr = 0;
   for (size_t i = 0; i < end; ++i) {
      running_sgpr += scratch->live_sgpr[i];
      running_vgpr += scratch->live_vgpr[i];
      if (i < first)
         continue;
      pressure.sgpr_peak = MAX2(pressure.sgpr_peak, (unsigned)running_sgpr);
      pressure.vgpr_peak = MAX2(pressure.vgpr_peak, (unsigned)running_vgpr);
      pressure.sgpr_live_slots += running_sgpr;
      pressure.vgpr_live_slots += running_vgpr;
   }
   return pressure;
}


/* Bottom-up pressure ordering for one run of movable instructions.
 *
 * Scheduling decides register pressure before the allocator runs.  The classic
 * answer (Sethi-Ullman; Cooper/Dasgupta/Eckstein; the RegPressure heuristic in
 * LLVM's MachineScheduler) is to build the block backwards and, at every step,
 * schedule the ready instruction whose execution closes the most live ranges
 * and opens the fewest: a definition's own result stops being live when it is
 * scheduled, and its sources become live from that point.
 *
 * So the priority is the net change in live values, and the height (the
 * latency-weighted longest path to the end of the run) only breaks ties, which
 * keeps dependent chains in critical-path order.  Ties on both fall back to the
 * lowest index, so an already-good block is left alone.
 *
 * This is a pure reordering: it writes order[] and never touches the IR. */
static bool
lco_schedule_pressure_run(const struct lco_dependency_dag *dag,
                          const struct lco_block *block, uint32_t first,
                          uint32_t count, const uint32_t *height,
                          uint32_t *order, bool *out_of_memory)
{
   struct pressure_node {
      uint32_t consumers, pred_start;
      int delta;
   };
   struct pressure_node *nodes = calloc((size_t)count + 1, sizeof(*nodes));
   uint32_t *predecessors = NULL;
   bool ok = false;
   *out_of_memory = false;
   if (!nodes)
      goto oom;
   for (uint32_t i = 0; i < count; ++i) {
      const struct lco_instr *instr = block->instructions[first + i];
      for (unsigned s = 0; s < instr->num_srcs; ++s)
         nodes[i].delta += instr->srcs[s].kind == LCO_INDEX_TEMP;
      for (unsigned d = 0; d < instr->num_defs; ++d)
         nodes[i].delta -= instr->defs[d].kind == LCO_INDEX_TEMP;

      for (uint32_t e = dag->edge_start[first + i]; e < dag->edge_start[first + i + 1]; ++e) {
         uint32_t succ = dag->edges[e];
         if (succ >= first && succ < first + count) {
            ++nodes[i].consumers;
            ++nodes[succ - first].pred_start;
         }
      }
   }

   /* Turn the counts into end offsets. Filling backwards leaves each
    * pred_start pointing at the first predecessor in its slice. */
   uint32_t edges = 0;
   for (uint32_t i = 0; i <= count; ++i) {
      edges += nodes[i].pred_start;
      nodes[i].pred_start = edges;
   }
   if (edges) {
      predecessors = calloc(edges, sizeof(*predecessors));
      if (!predecessors)
         goto oom;
      for (uint32_t i = 0; i < count; ++i) {
         for (uint32_t e = dag->edge_start[first + i]; e < dag->edge_start[first + i + 1]; ++e) {
            uint32_t succ = dag->edges[e];
            if (succ >= first && succ < first + count)
               predecessors[--nodes[succ - first].pred_start] = i;
         }
      }
   }

   for (uint32_t pos = count; pos-- > 0;) {
      uint32_t best = UINT32_MAX;
      for (uint32_t i = 0; i < count; ++i) {
         if (!nodes[i].consumers &&
             (best == UINT32_MAX || nodes[i].delta < nodes[best].delta ||
              (nodes[i].delta == nodes[best].delta && height[first + i] > height[first + best])))
            best = i;
      }
      if (best == UINT32_MAX)
         goto finish;
      order[pos] = first + best;
      nodes[best].consumers = UINT32_MAX;
      for (uint32_t e = nodes[best].pred_start; e < nodes[best + 1].pred_start; ++e)
         --nodes[predecessors[e]].consumers;
   }
   ok = true;
   goto finish;
oom:
   *out_of_memory = true;
finish:
   free(predecessors);
   free(nodes);
   return ok;
}


static size_t
lco_pressure_block_cap(void)
{
   const char *value = lco_flag_value(LCO_FLAG_PRESSURE_BLOCK_CAP);
   const long parsed = value ? strtol(value, NULL, 10) : 0;
   return parsed > 0 ? (size_t)parsed : 512;
}

/* Keep any candidate within the previous peak in both register files. */
static bool
lco_accept_schedule(const struct lco_liveness *live, struct lco_block *block,
                    uint32_t first, uint32_t count, const uint32_t *order,
                    struct lco_instr **saved, struct lco_pressure_scratch *scratch,
                    struct lco_run_pressure before, bool need_reduction)
{
   memcpy(saved, block->instructions + first, count * sizeof(*saved));
   for (uint32_t i = 0; i < count; ++i)
      block->instructions[first + i] = saved[order[i] - first];

   const struct lco_run_pressure after =
      lco_schedule_pressure(live, block, first, first + count, scratch);
   /* At equal peak, extending lifetimes leaves fewer choices for physical
    * tuples and coalescing. An ILP reorder must reduce both file totals so
    * a neutral result in either file cannot increase the post-RA footprint. */
   if (after.sgpr_peak > before.sgpr_peak || after.vgpr_peak > before.vgpr_peak ||
       (need_reduction && after.sgpr_peak == before.sgpr_peak &&
                          after.vgpr_peak == before.vgpr_peak) ||
       (!need_reduction && after.sgpr_peak == before.sgpr_peak &&
        after.vgpr_peak == before.vgpr_peak &&
        (after.sgpr_live_slots >= before.sgpr_live_slots ||
         after.vgpr_live_slots >= before.vgpr_live_slots))) {
      memcpy(block->instructions + first, saved, count * sizeof(*saved));
      return false;
   }
   return true;
}

/* Bring ready vector additions forward across independent sample requests.
 * Preserve FP evaluation order within each chain and keep two requests
 * outstanding. A gate change, bundle or any other effect ends the region. */
static void
lco_schedule_sample_sums(struct lco_program *program, struct lco_block *block)
{
   struct lco_instr **ins = block->instructions;
   for (size_t i = 1; i < block->instruction_count; ++i) {
      struct lco_instr *add = ins[i];
      if (add->opcode != LCO_OPCODE_V_ADD_F32 || add->is_memory_fence ||
          add->defs[0].kind != LCO_INDEX_TEMP ||
          lco_instr_in_schedule_bundle(program, block, i))
         continue;
      size_t pos = i;
      unsigned samples = 0;
      while (pos && i - pos < 96) {
         const struct lco_instr *prev = ins[pos - 1];
         if (prev->gate.kind != add->gate.kind || prev->gate.value != add->gate.value ||
             prev->gate.modifiers != add->gate.modifiers || prev->is_memory_fence ||
             lco_instr_in_schedule_bundle(program, block, pos - 1) ||
             lco_registers_conflict(prev, add))
            break;
         if (prev->opcode == LCO_OPCODE_SAMP)
            ++samples;
         else if (prev->opcode != LCO_OPCODE_V_ADD_F32 &&
                  prev->opcode != LCO_OPCODE_V_MOV_IMM_B32 &&
                  prev->opcode != LCO_OPCODE_P_PARALLELCOPY3)
            break;
         --pos;
      }
      if (samples < 2)
         continue;
      /* Do not pull coordinate calculations ahead of the texture stream. */
      if (!pos || (ins[pos - 1]->opcode != LCO_OPCODE_SAMP &&
                   ins[pos - 1]->opcode != LCO_OPCODE_V_ADD_F32) ||
          !lco_registers_conflict(ins[pos - 1], add))
         continue;
      /* With an even number of requests left, this pair is complete.
       * Otherwise keep the next independent request ahead of the add. */
      if (samples & 1) {
         while (pos < i && ins[pos++]->opcode != LCO_OPCODE_SAMP)
            ;
      }
      memmove(ins + pos + 1, ins + pos, (i - pos) * sizeof(*ins));
      ins[pos] = add;
   }
}

/* Sink a weighted sum past one independent gradient sample. Only move
 * SSA arithmetic, never the texture operation across another memory op. */
static void
lco_pair_samples(struct lco_program *program, struct lco_block *block)
{
   struct lco_instr **ins = block->instructions;
   for (size_t i = 0; i < block->instruction_count; ++i) {
      if (ins[i]->opcode != LCO_OPCODE_SAMP_D_W6)
         continue;
      size_t split = i + 1;
      size_t end = split;
      for (; end < block->instruction_count && end - i <= 24; ++end) {
         const struct lco_instr *op = ins[end];
         if (op->gate.kind != ins[i]->gate.kind || op->gate.value != ins[i]->gate.value ||
             op->gate.modifiers != ins[i]->gate.modifiers ||
             lco_instr_in_schedule_bundle(program, block, end) || op->is_memory_fence)
            break;
         for (unsigned d = 0; d < op->num_defs; ++d)
            if (op->defs[d].kind != LCO_INDEX_TEMP || op->defs[d].reg_class != LCO_REG_VGPR)
               goto next;
         switch (op->opcode) {
         case LCO_OPCODE_V_MUL_F32:
         case LCO_OPCODE_V_MAC_F32:
            split = end + 1;
            continue;
         case LCO_OPCODE_V_MOV_IMM_B32:
            continue;
         case LCO_OPCODE_V_FMA_F32:
         case LCO_OPCODE_P_QUAD_PERM:
         case LCO_OPCODE_P_QUAD_SUB:
         case LCO_OPCODE_P_PARALLELCOPY6:
            continue;
         case LCO_OPCODE_SAMP_D_W6:
            break;
         default:
            goto next;
         }
         if (split == i + 1 || split - i > 10)
            break;
         struct lco_instr *sum[9];
         for (size_t j = i + 1; j < split; ++j) {
            if (ins[j]->opcode != LCO_OPCODE_V_MOV_IMM_B32 &&
                ins[j]->opcode != LCO_OPCODE_V_MUL_F32 &&
                ins[j]->opcode != LCO_OPCODE_V_MAC_F32)
               goto next;
            for (size_t k = split; k <= end; ++k)
               for (unsigned s = 0; s < ins[k]->num_srcs; ++s)
                  if (ins[k]->srcs[s].kind == LCO_INDEX_TEMP &&
                      ins[k]->srcs[s].value == ins[j]->defs[0].value)
                     goto next;
         }
         size_t n = split - i - 1;
         memcpy(sum, ins + i + 1, n * sizeof(*sum));
         memmove(ins + i + 1, ins + split, (end - split + 1) * sizeof(*sum));
         memcpy(ins + end + 1 - n, sum, n * sizeof(*sum));
         i = end;
         break;
      }
next:
      continue;
   }
}

enum lco_status
lco_schedule_program(struct lco_program *program)
{
   if (!program)
      return LCO_ERROR_INVALID_ARGUMENT;
   const bool ilp = lco_flag_bool(LCO_FLAG_DAG_SCHEDULE);
   const bool pressure = !lco_flag_bool(LCO_FLAG_NO_SCHEDULE_PRESSURE);
   if ((!ilp && !pressure) || !program->next_temp)
      return LCO_SUCCESS;

   const size_t cap = lco_pressure_block_cap();
   size_t max_count = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      const size_t count = program->blocks[b]->instruction_count;
      if (count <= cap && program->stage == MESA_SHADER_FRAGMENT) {
         lco_schedule_sample_sums(program, program->blocks[b]);
         lco_pair_samples(program, program->blocks[b]);
      }
      if (count <= cap)
         max_count = MAX2(max_count, count);
   }
   if (max_count < 3)
      return LCO_SUCCESS;

   struct lco_liveness live;
   struct lco_pressure_scratch scratch;
   if (!lco_liveness_build(program, &live))
      goto oom;
   if (!live.resolvable) {
      lco_liveness_finish(&live);
      return LCO_SUCCESS;
   }
   if (!lco_pressure_scratch_init(&scratch, program->next_temp, max_count)) {
      lco_liveness_finish(&live);
      goto oom;
   }

   uint32_t *height = calloc(max_count, sizeof(*height));
   uint32_t *latency = calloc(max_count, sizeof(*latency));
   uint32_t *issue = calloc(max_count, sizeof(*issue));
   uint32_t *order = calloc(max_count, sizeof(*order));
   struct lco_instr **saved = calloc(max_count, sizeof(*saved));
   bool ok = height && latency && issue && order && saved;
   for (size_t b = 0; ok && b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      const size_t count = block->instruction_count;
      if (count < 3 || count > max_count)
         continue;
      struct lco_dependency_dag dag = {0};
      for (size_t first = 0; ok && first < count;) {
         if (!lco_dag_schedulable(program, block, first)) {
            ++first;
            continue;
         }
         size_t end = first + 1;
         while (end < count && lco_dag_schedulable(program, block, end))
            ++end;
         const uint32_t run = end - first;
         if (run >= 3) {
            if (!dag.edge_start) {
               ok = lco_dependency_dag_build(program, b, &dag);
               if (!ok)
                  break;
               for (size_t i = 0; i < count; ++i) {
                  const struct lco_instr *instr = block->instructions[i];
                  const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
                  latency[i] = lco_dag_instruction_latency(instr);
                  issue[i] = MAX2(1, info->issue_ticks);
               }
               lco_dependency_dag_compute_heights(&dag, latency, height);
            }
            /* The DAG indices still name the original order in this run.
             * Choose one candidate before changing any instruction slots. */
            const struct lco_run_pressure before =
               lco_schedule_pressure(&live, block, first, end, &scratch);
            bool placed = false;
            if (ilp) {
               for (size_t pos = first; pos < end; ++pos)
                  order[pos - first] = pos;
               /* Only dependency chains establish a result ready time. */
               for (size_t pos = first; ok && pos < end;) {
                  const size_t begin = pos;
                  while (pos < end && lco_opcode_infos[block->instructions[pos]->opcode].cost_kind ==
                                      LCO_SCHEDULE_COST_CHAIN)
                     ++pos;
                  if (pos - begin >= 2)
                     ok = lco_dependency_dag_schedule_range(&dag, latency, issue, begin,
                                                            pos - begin, order + (begin - first));
                  if (pos < end)
                     ++pos;
               }
               bool reordered = false;
               for (size_t i = 0; ok && i < run && !reordered; ++i)
                  reordered = order[i] != first + i;
               if (reordered)
                  placed = lco_accept_schedule(&live, block, first, run, order,
                                               saved, &scratch, before, false);
            }
            if (ok && !placed && pressure) {
               bool allocation_failure;
               const bool ordered = lco_schedule_pressure_run(&dag, block, first, run, height,
                                                               order, &allocation_failure);
               ok = !allocation_failure;
               if (ordered)
                  lco_accept_schedule(&live, block, first, run, order, saved, &scratch, before, true);
            }
         }
         first = end;
      }
      lco_dependency_dag_finish(&dag);
      if (ok && program->stage == MESA_SHADER_VERTEX) {
         /* Pair neighbouring uniform rows after pressure scheduling. Only
          * cross plain vector arithmetic with independent registers. */
         struct lco_instr **ins = block->instructions;
         for (size_t i = 0; i + 1 < count; ++i) {
            if (ins[i]->opcode != LCO_OPCODE_LOAD_S_BUFF_W4 ||
                ins[i]->is_memory_fence ||
                lco_instr_in_schedule_bundle(program, block, i))
               continue;
            size_t j = i + 1;
            while (j < count && j - i <= 8 &&
                   (ins[j]->opcode == LCO_OPCODE_V_MUL_F32 ||
                    ins[j]->opcode == LCO_OPCODE_V_MAC_F32 ||
                    ins[j]->opcode == LCO_OPCODE_V_ADD_F32) &&
                   !ins[j]->is_memory_fence &&
                   !lco_instr_in_schedule_bundle(program, block, j))
               ++j;
            if (j >= count || ins[j]->opcode != ins[i]->opcode ||
                ins[j]->is_memory_fence ||
                lco_instr_in_schedule_bundle(program, block, j))
               continue;
            struct lco_instr *row = ins[j];
            size_t k = i + 1;
            while (k < j && !lco_registers_conflict(row, ins[k]))
               ++k;
            if (k == j) {
               memmove(ins + i + 2, ins + i + 1, (j - i - 1) * sizeof(*ins));
               ins[++i] = row;
            }
         }
      }
   }

   free(saved);
   free(order);
   free(issue);
   free(latency);
   free(height);
   lco_pressure_scratch_finish(&scratch);
   lco_liveness_finish(&live);
   if (ok)
      return LCO_SUCCESS;
oom:
   program->failure = LCO_FAILURE_OUT_OF_MEMORY;
   return LCO_ERROR_OUT_OF_MEMORY;
}
