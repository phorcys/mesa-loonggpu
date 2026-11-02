/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* Lowering phis.
 *
 * A phi is a definition whose sources belong to different CFG edges: the value
 * written into the phi's temporary is the source of the edge the block was
 * entered through.  Nothing else in the compiler can read that, so the phi
 * lives only between selection and this pass, which rewrites it into one copy
 * per predecessor.
 *
 * Source order is the predecessor order of the block in the CFG
 * (lco_cfg_build's preds array), the only order the selector and this pass can
 * agree on without storing an edge in each source.
 *
 * A swap needs a scratch: with x = phi(y) and y = phi(x) on the same edge, the
 * copies have to read both sources before writing either destination.  The pass
 * detects that shape once per block and copies through a temporary instead. */

#include "lco_cfg.h"
#include "lco_flags.h"
#include "lco_passes.h"

#include <stdlib.h>

static bool
lower_phis_error(char *error, size_t error_size, enum lco_status status,
                 const char *message)
{
   if (error && error_size)
      snprintf(error, error_size, "%s", message);
   return status == LCO_SUCCESS;
}

/* Insert the copies for one edge before the predecessor's terminator. */
static bool
lower_phis_edge(struct lco_program *program, struct lco_block *pred,
                const struct lco_instr **phis, unsigned phi_count,
                unsigned edge, bool swap, char *error, size_t error_size)
{
   /* The copies go where the edge leaves the block: before the terminator, or
    * at the end when the block has none (a fallthrough). */
   size_t at = pred->instruction_count;
   while (at > 0) {
      const struct lco_instr *last = pred->instructions[at - 1];
      if (!lco_opcode_infos[last->opcode].is_terminator)
         break;
      --at;
   }

   /* Read every source first when a swap is possible: they are consumed by
    * the copies below, and a destination written before its source is read
    * would change the value. */
   struct lco_index *scratch = NULL;
   if (swap) {
      scratch = calloc(phi_count, sizeof(*scratch));
      if (!scratch)
         return lower_phis_error(error, error_size,
                                 LCO_ERROR_OUT_OF_MEMORY,
                                 "out of memory lowering a phi");
      for (unsigned p = 0; p < phi_count; ++p)
         scratch[p] = lco_temp(program, phis[p]->defs[0].reg_class);
   }

   /* Vector phi copies go out as one parallel copy per group: the sources are
    * read before any destination is written, which is the hazard the scratch
    * chain above pays for with an extra instruction per edge.  The group sizes
    * are the ones the ISA has an opcode for; 5 to 7 are padded to 8 with
    * identity copies, which the dead-code pass removes. */
   unsigned vgpr[LCO_MAX_SRCS];
   unsigned vgpr_count = 0;
   for (unsigned p = 0; p < phi_count; ++p) {
      const struct lco_instr *phi = phis[p];
      if (edge >= phi->num_srcs) {
         free(scratch);
         return lower_phis_error(error, error_size, LCO_ERROR_INVALID_IR,
                                 "phi has fewer sources than predecessors");
      }
      if (phi->defs[0].reg_class == LCO_REG_VGPR && !swap &&
          vgpr_count < LCO_MAX_SRCS) {
         vgpr[vgpr_count++] = p;
         continue;
      }
      const struct lco_index dest = swap ? scratch[p] : phi->defs[0];
      struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
      if (!copy || !lco_instr_set_def(copy, 0, dest) ||
          !lco_instr_set_src(copy, 0, phi->srcs[edge])) {
         free(scratch);
         return lower_phis_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to build a phi copy");
      }
      copy->is_phi_copy = true;
      if (!lco_block_insert_instr_at(pred, at, copy)) {
         free(scratch);
         return lower_phis_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to insert a phi copy");
      }
      ++at;
   }
   for (unsigned base = 0; base < vgpr_count; base += 9) {
      unsigned group = vgpr_count - base;
      if (group > 9)
         group = 9;
      enum lco_opcode opcode = LCO_OPCODE_P_PARALLELCOPY2;
      unsigned width = group;
      switch (group) {
      case 2: opcode = LCO_OPCODE_P_PARALLELCOPY2; break;
      case 3: opcode = LCO_OPCODE_P_PARALLELCOPY3; break;
      case 4: opcode = LCO_OPCODE_P_PARALLELCOPY4; break;
      case 8: opcode = LCO_OPCODE_P_PARALLELCOPY8; break;
      case 9: opcode = LCO_OPCODE_P_PARALLELCOPY9; break;
      case 5: case 6: case 7:
         opcode = LCO_OPCODE_P_PARALLELCOPY8;
         width = 8;
         break;
      default:
         /* A single vector phi is one copy. */
         opcode = LCO_OPCODE_P_COPY;
         break;
      }
      struct lco_instr *group_instr = lco_instr_create(opcode);
      if (!group_instr) {
         free(scratch);
         return lower_phis_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to build a parallel phi copy");
      }
      for (unsigned k = 0; k < width; ++k) {
         if (k < group) {
            const struct lco_instr *phi = phis[vgpr[base + k]];
            if (!lco_instr_set_def(group_instr, k, phi->defs[0]) ||
                !lco_instr_set_src(group_instr, k, phi->srcs[edge])) {
               free(scratch);
               return lower_phis_error(error, error_size,
                                       LCO_ERROR_OUT_OF_MEMORY,
                                       "failed to fill a parallel phi copy");
            }
            continue;
         }
         /* Padding: an identity copy on its own temporary. */
         const struct lco_index pad = lco_temp(program, LCO_REG_VGPR);
         if (!lco_instr_set_def(group_instr, k, pad) ||
             !lco_instr_set_src(group_instr, k, pad)) {
            free(scratch);
            return lower_phis_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to pad a parallel phi copy");
         }
      }
      group_instr->is_phi_copy = true;
      if (!lco_block_insert_instr_at(pred, at, group_instr)) {
         free(scratch);
         return lower_phis_error(error, error_size, LCO_ERROR_OUT_OF_MEMORY,
                                 "failed to insert a parallel phi copy");
      }
      ++at;
   }

   if (swap) {
      for (unsigned p = 0; p < phi_count; ++p) {
         struct lco_instr *copy = lco_instr_create(LCO_OPCODE_P_COPY);
         if (!copy || !lco_instr_set_def(copy, 0, phis[p]->defs[0]) ||
             !lco_instr_set_src(copy, 0, scratch[p])) {
            free(scratch);
            return lower_phis_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to build a phi destination copy");
         }
         copy->is_phi_copy = true;
         if (!lco_block_insert_instr_at(pred, at, copy)) {
            free(scratch);
            return lower_phis_error(error, error_size,
                                    LCO_ERROR_OUT_OF_MEMORY,
                                    "failed to insert a phi destination copy");
         }
         ++at;
      }
      free(scratch);
   }
   return true;
}

bool
lco_lower_phis_program(struct lco_program *program)
{
   if (!program || !program->block_count)
      return true;
   bool any_phi = false;
   for (size_t b = 0; b < program->block_count && !any_phi; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (lco_opcode_infos[block->instructions[i]->opcode].is_phi) {
            any_phi = true;
            break;
         }
   }
   if (!any_phi)
      return true;

   struct lco_cfg cfg = {0};
   if (!lco_cfg_build(program, &cfg) || !cfg.resolvable) {
      lco_cfg_finish(&cfg);
      return true;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      const struct lco_instr **phis = NULL;
      unsigned phi_count = 0;
      for (size_t i = 0; i < block->instruction_count; ++i)
         if (lco_opcode_infos[block->instructions[i]->opcode].is_phi)
            ++phi_count;
      if (!phi_count)
         continue;
      phis = calloc(phi_count, sizeof(*phis));
      if (!phis) {
         lco_cfg_finish(&cfg);
         return false;
      }
      unsigned n = 0;
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *instr = block->instructions[i];
         if (lco_opcode_infos[instr->opcode].is_phi)
            phis[n++] = instr;
      }
      const unsigned edges =
         (unsigned)(cfg.pred_start[b + 1] - cfg.pred_start[b]);
      /* A block reached on no edge is an error the selector never produces; a
       * phi there has no source to read. */
      if (!edges) {
         free(phis);
         lco_cfg_finish(&cfg);
         return false;
      }
      for (unsigned p = 0; p < phi_count; ++p) {
         if (phis[p]->num_srcs != edges) {
            free(phis);
            lco_cfg_finish(&cfg);
            return false;
         }
      }

      /* A swap is possible when some phi's destination is another phi's source
       * on the same edge: then all sources have to be read before any
       * destination is written. */
      bool swap = false;
      for (unsigned p = 0; p < phi_count && !swap; ++p) {
         if (phis[p]->defs[0].kind != LCO_INDEX_TEMP)
            continue;
         for (unsigned q = 0; q < phi_count && !swap; ++q)
            if (p != q && phis[q]->srcs[0].kind == LCO_INDEX_TEMP &&
                phis[q]->srcs[0].value == phis[p]->defs[0].value)
               swap = true;
      }

      for (unsigned e = 0; e < edges; ++e) {
         const uint32_t pred_index = cfg.preds[cfg.pred_start[b] + e];
         if (pred_index >= program->block_count) {
            free(phis);
            lco_cfg_finish(&cfg);
            return false;
         }
         if (!lower_phis_edge(program, program->blocks[pred_index], phis,
                              phi_count, e, swap, NULL, 0)) {
            free(phis);
            lco_cfg_finish(&cfg);
            return false;
         }
      }

      /* The phis have become copies: remove them from the block.  Walk backwards
       * so the indices stay valid. */
      for (size_t i = block->instruction_count; i > 0; --i)
         if (lco_opcode_infos[block->instructions[i - 1]->opcode].is_phi)
            lco_block_remove_instr_at(block, i - 1);
      free(phis);
   }

   lco_cfg_finish(&cfg);
   return true;
}
