/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* SSA destruction.
 *
 * The selector emits merge values as copies (p_copy and the p_parallelcopyN
 * family) instead of phi nodes, so this pass is where SSA ends.  It runs
 * after register allocation, when the operands are physical and may
 * overlap, and turns every copy into real moves.  A VGPR parallel copy is
 * scheduled as independent moves plus a cycle-breaking scratch VGPR; scalar
 * copies keep their order because their producers hand out disjoint
 * destinations. */

#include "lco_passes.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

struct lco_lowered_move {
   enum lco_opcode opcode;
   struct lco_index def;
   struct lco_index src;
};

/* The schedule holds one entry per destination component, so its width is the
 * widest definition group the opcode model declares; the move buffer also has
 * to hold the cycle-breaking scratch move.  Both are checked against the model
 * rather than assumed. */
#define LCO_SSA_MAX_MOVES 18
_Static_assert(LCO_MAX_DEF_GROUP_SIZE <= 10,
               "a parallel copy wider than the schedule was added");
_Static_assert(LCO_MAX_DEF_GROUP_SIZE + 8 <= LCO_SSA_MAX_MOVES,
               "LCO_SSA_MAX_MOVES is too small for the widest group");


bool
lco_eliminate_ssa(struct lco_program *program, char *error, size_t error_size)
{
   if (!program) {
      if (error && error_size)
         snprintf(error, error_size, "program is NULL");
      return false;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         if (instr->opcode == LCO_OPCODE_P_COPY) {
            /* Copies that copy propagation could not fold (cross-block phi
             * predecessors, differing register classes) lower to moves. */
            const struct lco_index def = instr->defs[0];
            const struct lco_index src = instr->srcs[0];
            const bool scalar =
               def.reg_class == LCO_REG_SGPR || def.reg_class == LCO_REG_SCC;
            const bool vgpr_to_sgpr =
               def.reg_class == LCO_REG_SGPR &&
               src.reg_class == LCO_REG_VGPR;
            /* A provably per-lane source must not be narrowed to a scalar by
             * silently taking lane 0; that needs an explicit first-lane form
             * (v_firstv2s) or a proof that the value is uniform. */
            if (vgpr_to_sgpr && src.uniformity == LCO_UNIFORM_NO) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "VGPR->SGPR copy from a per-lane source needs an "
                           "explicit first-lane narrowing (A7)");
               return false;
            }
            if (def.reg_class == LCO_REG_SCC && src.reg_class == LCO_REG_VGPR) {
               if (error && error_size)
                  snprintf(error, error_size,
                           "cross-class copy from VGPR to SCC is not supported");
               return false;
            }
            struct lco_instr *move;
            if (def.reg_class == LCO_REG_LANE_MASK &&
                src.reg_class == LCO_REG_LANE_MASK &&
                (def.kind == LCO_INDEX_FIXED || src.kind == LCO_INDEX_FIXED)) {
               /* Mask to mask is a plain scalar move; the fallback below
                * rebuilds a mask from a truth value and would compare the mask
                * itself against zero.  Mask registers are ordinary s_mov
                * operands, which is what the mask spill uses when it keeps the
                * saved value in an execution-mask register. */
               move = lco_instr_create(LCO_OPCODE_S_MOV_B32);
               if (!move || !lco_instr_set_def(move, 0, def) ||
                   !lco_instr_set_src(move, 0, src)) {
                  const bool oom = move == NULL;
                  free(move);
                  if (oom)
                     program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  if (error && error_size)
                     snprintf(error, error_size,
                              oom ? "out of memory"
                                  : "failed to lower a mask-to-mask copy");
                  return false;
               }
            } else if (def.reg_class == LCO_REG_LANE_MASK) {
               /* A lane mask cannot be the destination of a data move;
                * comparing the boolean source against zero rebuilds the
                * mask (all sources are non-zero/zero truth values). */
               move = lco_instr_create(LCO_OPCODE_V_CMP_LG_I32);
               if (!move ||
                   !lco_instr_set_def(move, 0, def) ||
                   !lco_instr_set_src(move, 0, src) ||
                   !lco_instr_set_src(move, 1,
                                      (struct lco_index){
                                         .kind = LCO_INDEX_CONSTANT,
                                         .value = 0,
                                      })) {
                  const bool oom = move == NULL;
                  free(move);
                  if (oom)
                     program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  if (error && error_size)
                     snprintf(error, error_size,
                              oom ? "out of memory"
                                  : "failed to lower a mask copy");
                  return false;
               }
            } else {
               move = lco_instr_create(vgpr_to_sgpr
                                          ? LCO_OPCODE_V_FIRSTV2S_B32
                                          : scalar ? LCO_OPCODE_S_MOV_B32
                                                   : LCO_OPCODE_V_MOV_B32);
               if (!move ||
                   !lco_instr_set_def(move, 0, def) ||
                   !lco_instr_set_src(move, 0, src)) {
                  const bool oom = move == NULL;
                  free(move);
                  if (oom)
                     program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  if (error && error_size)
                     snprintf(error, error_size,
                              oom ? "out of memory"
                                  : "failed to lower a copy");
                  return false;
               }
            }
            /* A copy inside a divergent region runs under the region's mask.
             * The emitter records the selector on the pseudo, which has no
             * encoding of its own, so the real move has to carry it. */
            move->pj2 = instr->pj2;
            move->exec_domain = instr->exec_domain;
            block->instructions[i] = move;
            free(instr);
            continue;
         }

         if (lco_opcode_infos[instr->opcode].is_ssa_parallel_copy) {
            /* The scalar forms are the ones whose destinations live in the
             * SGPR file; derive that from the operand rather than listing the
             * two opcodes. */
            const bool scalar =
               instr->num_defs && instr->defs[0].reg_class == LCO_REG_SGPR;
            const unsigned component_count =
               lco_opcode_infos[instr->opcode].def_group_size;
            struct lco_lowered_move moves[LCO_SSA_MAX_MOVES];
            unsigned move_count = 0;
            bool valid = true;

            if (!scalar) {
               /* Post-RA VGPR parallel copies are lowered with a
                * sequential-vs-cycle schedule and one scratch VGPR, because
                * the pre-RA operands may now overlap and a plain sequence of
                * v_mov instructions would clobber still-needed sources. */
               struct {
                  bool used;
                  struct lco_index def;
                  struct lco_index src;
               } copies[LCO_MAX_DEF_GROUP_SIZE] = {0};
               bool done[LCO_MAX_DEF_GROUP_SIZE] = {0};

               for (unsigned component = 0; component < component_count;
                    ++component) {
                  const struct lco_index def = instr->defs[component];
                  const struct lco_index src = instr->srcs[component];
                  if (def.kind != LCO_INDEX_FIXED ||
                      def.reg_class != LCO_REG_VGPR ||
                      (src.kind != LCO_INDEX_FIXED &&
                       src.kind != LCO_INDEX_CONSTANT) ||
                      (src.kind == LCO_INDEX_FIXED &&
                       src.reg_class != LCO_REG_VGPR &&
                       src.reg_class != LCO_REG_SGPR)) {
                     valid = false;
                     break;
                  }
                  if (src.kind == LCO_INDEX_FIXED &&
                      src.reg_class == def.reg_class &&
                      src.value == def.value && src.modifiers == 0) {
                     /* Only a plain self-copy is already in place: a
                      * modified source (`v5 = -v5`) still has to be
                      * materialized. */
                     done[component] = true;
                     continue;
                  }
                  copies[component].used = true;
                  copies[component].def = def;
                  copies[component].src = src;
               }

               while (valid) {
                  unsigned remaining = 0;
                  unsigned first = component_count;
                  for (unsigned component = 0;
                       component < component_count; ++component) {
                     if (!done[component] && copies[component].used) {
                        ++remaining;
                        if (first == component_count)
                           first = component;
                     }
                  }
                  if (!remaining)
                     break;

                  /* Prefer a copy whose destination is not needed as the
                   * VGPR source of another pending copy. */
                  unsigned ready = component_count;
                  for (unsigned component = 0;
                       component < component_count; ++component) {
                     if (done[component] || !copies[component].used)
                        continue;
                     bool dest_is_source = false;
                     for (unsigned other = 0;
                          other < component_count; ++other) {
                        if (other == component || done[other] ||
                            !copies[other].used)
                           continue;
                        if (copies[other].src.kind == LCO_INDEX_FIXED &&
                            copies[other].src.reg_class == LCO_REG_VGPR &&
                            copies[other].src.value ==
                               copies[component].def.value) {
                           dest_is_source = true;
                           break;
                        }
                     }
                     if (!dest_is_source) {
                        ready = component;
                        break;
                     }
                  }

                  if (ready != component_count) {
                     struct lco_index src = copies[ready].src;
                     enum lco_opcode opcode =
                        src.kind == LCO_INDEX_CONSTANT
                           ? LCO_OPCODE_V_MOV_IMM_B32
                           : LCO_OPCODE_V_MOV_B32;
                     if (move_count == ARRAY_SIZE(moves)) {
                        valid = false;
                        break;
                     }
                     moves[move_count++] = (struct lco_lowered_move){
                        .opcode = opcode,
                        .def = copies[ready].def,
                        .src = src,
                     };
                     done[ready] = true;
                     continue;
                  }

                  /* All remaining destinations are still needed as sources,
                   * so they form one or more cycles.  Break the cycle chosen
                   * by first: save its source in the scratch VGPR, emit the
                   * cycle's later moves backwards (each source register is
                   * read before it is overwritten), then close the cycle
                   * from scratch. */
                  struct lco_index scratch = {
                     .kind = LCO_INDEX_FIXED,
                     .reg_class = LCO_REG_VGPR,
                     .value = program->vgpr_count,
                  };
                  if (move_count == ARRAY_SIZE(moves)) {
                     valid = false;
                     break;
                  }
                  moves[move_count++] = (struct lco_lowered_move){
                     .opcode = copies[first].src.kind == LCO_INDEX_CONSTANT
                                  ? LCO_OPCODE_V_MOV_IMM_B32
                                  : LCO_OPCODE_V_MOV_B32,
                     .def = scratch,
                     .src = copies[first].src,
                  };
                  program->parallel_copy_scratch_used = true;

                  unsigned chain[10];
                  unsigned chain_count = 0;
                  unsigned cur = first;
                  for (;;) {
                     chain[chain_count++] = cur;
                     unsigned next = component_count;
                     for (unsigned candidate = 0;
                          candidate < component_count; ++candidate) {
                        if (done[candidate] || !copies[candidate].used)
                           continue;
                        if (copies[candidate].src.kind ==
                               LCO_INDEX_FIXED &&
                            copies[candidate].src.reg_class ==
                               LCO_REG_VGPR &&
                            copies[candidate].src.value ==
                               copies[cur].def.value) {
                           next = candidate;
                           break;
                        }
                     }
                     if (next == component_count) {
                        /* The no-ready scan guarantees a cycle, so a chain
                         * that does not close points at invalid IR. */
                        valid = false;
                        break;
                     }
                     if (next == first)
                        break;
                     cur = next;
                  }
                  if (!valid)
                     break;

                  for (unsigned chain_index = chain_count;
                       chain_index > 1; --chain_index) {
                     unsigned component = chain[chain_index - 1];
                     struct lco_index src = copies[component].src;
                     enum lco_opcode opcode =
                        src.kind == LCO_INDEX_CONSTANT
                           ? LCO_OPCODE_V_MOV_IMM_B32
                           : LCO_OPCODE_V_MOV_B32;
                     if (move_count == ARRAY_SIZE(moves)) {
                        valid = false;
                        break;
                     }
                     moves[move_count++] = (struct lco_lowered_move){
                        .opcode = opcode,
                        .def = copies[component].def,
                        .src = src,
                     };
                  }
                  if (!valid)
                     break;
                  if (move_count == ARRAY_SIZE(moves)) {
                     valid = false;
                     break;
                  }
                  moves[move_count++] = (struct lco_lowered_move){
                     .opcode = LCO_OPCODE_V_MOV_B32,
                     .def = copies[first].def,
                     .src = scratch,
                  };
                  for (unsigned chain_index = 0;
                       chain_index < chain_count; ++chain_index)
                     done[chain[chain_index]] = true;
               }
            } else {
               /* Scalar parallel copies lower to a fixed order; their
                * producers keep destinations disjoint post-RA. */
               for (unsigned component = 0; component < component_count;
                    ++component) {
                  const struct lco_index def = instr->defs[component];
                  const struct lco_index src = instr->srcs[component];
                  enum lco_opcode opcode;
                  if (def.kind != LCO_INDEX_FIXED ||
                      def.reg_class != LCO_REG_SGPR) {
                     valid = false;
                     break;
                  }
                  if (src.kind == LCO_INDEX_CONSTANT)
                     opcode = LCO_OPCODE_S_MOV_IMM_B32;
                  else if (src.kind == LCO_INDEX_FIXED &&
                           src.reg_class == LCO_REG_SGPR)
                     opcode = LCO_OPCODE_S_MOV_B32;
                  else {
                     valid = false;
                     break;
                  }
                  if (move_count == ARRAY_SIZE(moves)) {
                     valid = false;
                     break;
                  }
                  moves[move_count++] = (struct lco_lowered_move){
                     .opcode = opcode,
                     .def = def,
                     .src = src,
                  };
               }
            }

            if (!valid) {
               if (error && error_size)
                  snprintf(error, error_size, "failed to lower %s",
                           info->name);
               return false;
            }

            const size_t old_count = block->instruction_count;
            if (move_count == 0) {
               /* Every copy was an identity; drop the pseudo entirely. */
               memmove(&block->instructions[i], &block->instructions[i + 1],
                       (old_count - i - 1) * sizeof(*block->instructions));
               --block->instruction_count;
               free(instr);
               /* The instruction that followed the dropped pseudo now
                * occupies slot i; revisit it.  For i == 0 the loop update must
                * not step over it, so wrap the counter. */
               if (i)
                  --i;
               else
                  i = (size_t)-1;
               continue;
            }
            if (old_count > SIZE_MAX - (move_count - 1)) {
               if (error && error_size)
                  snprintf(error, error_size, "out of memory");
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               return false;
            }

            /* Materialize every move before touching the block: if the splice
             * fails after the memmove, the relocated copies and the stale ones
             * at [i+1, i+m) alias in the array, and lco_program_finish would
             * free the same instruction twice.  Building first keeps the block
             * untouched until the splice is certain to complete. */
            struct lco_instr *built[ARRAY_SIZE(moves)];
            unsigned built_count = 0;
            for (unsigned m = 0; m < move_count; ++m) {
               struct lco_instr *move = lco_instr_create(moves[m].opcode);
               valid = move &&
                       lco_instr_set_def(move, 0, moves[m].def) &&
                       lco_instr_set_src(move, 0, moves[m].src);
               if (valid) {
                  move->pj2 = instr->pj2;
                  move->exec_domain = instr->exec_domain;
               }
               if (!valid) {
                  const bool oom = move == NULL;
                  free(move);
                  for (unsigned b = 0; b < built_count; ++b)
                     free(built[b]);
                  if (oom)
                     program->failure = LCO_FAILURE_OUT_OF_MEMORY;
                  if (error && error_size) {
                     if (oom)
                        snprintf(error, error_size, "out of memory");
                     else
                        snprintf(error, error_size, "failed to lower %s",
                                 info->name);
                  }
                  return false;
               }
               built[built_count++] = move;
            }

            const size_t new_count = old_count + move_count - 1;
            struct lco_instr **instructions =
               lco_realloc(block->instructions,
                       new_count * sizeof(*instructions));
            if (!instructions) {
               for (unsigned b = 0; b < built_count; ++b)
                  free(built[b]);
               if (error && error_size)
                  snprintf(error, error_size, "out of memory");
               program->failure = LCO_FAILURE_OUT_OF_MEMORY;
               return false;
            }
            block->instructions = instructions;
            memmove(&instructions[i + move_count], &instructions[i + 1],
                    (old_count - i - 1) * sizeof(*instructions));
            for (unsigned m = 0; m < move_count; ++m)
               instructions[i + m] = built[m];
            free(instr);
            block->instruction_count = new_count;
            block->instruction_capacity = new_count;
            i += move_count - 1;
            continue;
         }
      }
   }

   return true;
}
