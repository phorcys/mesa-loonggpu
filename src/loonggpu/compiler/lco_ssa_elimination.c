/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

/* After allocation, phi inputs on each edge and each tuple copy form a
 * simultaneous assignment. Emit moves only for words that change location. */

#include "lco_builder.h"
#include "lco_effects.h"
#include "lco_passes.h"
#include "lco_post_ra_liveness.h"
#include "lco_ra_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "lco_alloc_override.h"

static bool
same_register(struct lco_index a, struct lco_index b)
{
   return a.kind == LCO_INDEX_FIXED && b.kind == LCO_INDEX_FIXED &&
          lco_storage_class(a) == lco_storage_class(b) && a.value == b.value;
}

/* All original transfer operands stay reserved, including identity copies
 * and completed destinations. Multiple disjoint cycles can reuse the scratch
 * once the preceding cycle has closed. */
struct copy_registers {
   bool initialized;
   bool sgpr[LCO_ABI_ORDINARY_SGPR_COUNT];
   bool vgpr[LCO_ABI_VISIBLE_VGPR_COUNT];
};

static void
reserve_copy_operand(struct copy_registers *regs, struct lco_index index)
{
   if (index.kind != LCO_INDEX_FIXED)
      return;
   if (index.reg_class == LCO_REG_VGPR && index.value < ARRAY_SIZE(regs->vgpr))
      regs->vgpr[index.value] = true;
   if (lco_storage_class(index) == LCO_REG_SGPR && index.value < ARRAY_SIZE(regs->sgpr))
      regs->sgpr[index.value] = true;
}

static struct lco_index
copy_scratch(struct lco_builder *builder, size_t at, enum lco_reg_class file,
             struct copy_registers *regs)
{
   struct lco_program *program = builder->program;
   if (!regs->initialized) {
      lco_ra_mark_abi_registers(program, regs->sgpr, regs->vgpr);
      if (!lco_post_ra_mark_live_before(program, builder->block->index, at,
                                        regs->sgpr, regs->vgpr)) {
         program->failure = LCO_FAILURE_OUT_OF_MEMORY;
         return (struct lco_index){0};
      }
      regs->initialized = true;
   }
   const bool vector = file == LCO_REG_VGPR;
   const unsigned limit = vector ? lco_vgpr_limit(program) : ARRAY_SIZE(regs->sgpr);
   const bool *used = vector ? regs->vgpr : regs->sgpr;
   for (unsigned r = 0; r < limit; ++r) {
      if (used[r])
         continue;
      if (vector)
         program->vgpr_count = MAX2(program->vgpr_count, r + 1);
      else
         program->sgpr_count = MAX2(program->sgpr_count, r + 1);
      return lco_fixed(file, r);
   }
   program->failure = vector ? LCO_FAILURE_VGPR_EXHAUSTED : LCO_FAILURE_SGPR_EXHAUSTED;
   return (struct lco_index){0};
}

bool
lco_emit_physical_transfers(struct lco_builder *builder, size_t at,
                            struct lco_phi_transfer *moves, unsigned count,
                            struct lco_index gate, bool phi)
{
   const size_t start = at;
   const unsigned old_sgprs = builder->program->sgpr_count;
   const unsigned old_vgprs = builder->program->vgpr_count;
   struct copy_registers regs = {0};
   unsigned pending = 0;
   for (unsigned i = 0; i < count; ++i) {
      struct lco_index dst = moves[i].dst[0], src = moves[i].src[0];
      if (moves[i].words != 1 || dst.kind != LCO_INDEX_FIXED ||
          (dst.reg_class != LCO_REG_VGPR && dst.reg_class != LCO_REG_SGPR) ||
          (src.kind != LCO_INDEX_FIXED && src.kind != LCO_INDEX_CONSTANT)) {
         builder->program->failure = LCO_FAILURE_INVALID_IR;
         return false;
      }
      reserve_copy_operand(&regs, dst);
      reserve_copy_operand(&regs, src);
      if (!same_register(dst, src) || src.modifiers)
         moves[pending++] = moves[i];
   }
   while (pending) {
      unsigned ready = 0;
      for (; ready < pending; ++ready) {
         bool needed = false;
         for (unsigned j = 0; j < pending && !needed; ++j)
            needed = j != ready && same_register(moves[ready].dst[0], moves[j].src[0]);
         if (!needed)
            break;
      }
      struct lco_index dst, src;
      if (ready == pending) {
         /* Every remaining destination supplies another read. Save one word
          * in its own file before opening that cycle. */
         src = moves[0].src[0];
         dst = copy_scratch(builder, at, lco_storage_class(src), &regs);
         if (dst.kind == LCO_INDEX_UNDEF)
            goto rollback;
         moves[0].src[0] = dst;
      } else {
         dst = moves[ready].dst[0];
         src = moves[ready].src[0];
         --pending;
         memmove(moves + ready, moves + ready + 1, (pending - ready) * sizeof(*moves));
      }
      bool vector = dst.reg_class == LCO_REG_VGPR;
      bool imm = src.kind == LCO_INDEX_CONSTANT;
      /* Scalar transfers still need uniformity and SCC liveness at their
       * actual edge position. Keep their allocated operands on a copy until
       * all simultaneous assignments have been sequentialized. */
      enum lco_opcode op = LCO_OPCODE_P_COPY;
      if (vector)
         op = imm ? LCO_OPCODE_V_MOV_IMM_B32 : LCO_OPCODE_V_MOV_B32;
      struct lco_instr *move = lco_builder_insert_at(builder, at, op, 1, &dst, 1, &src);
      if (!move) {
         builder->program->failure = builder->error == LCO_BUILDER_OUT_OF_MEMORY
                                      ? LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
         goto rollback;
      }
      ++at;
      if (lco_instr_accepts_gate(move))
         move->gate = gate;
      move->is_phi_transfer = phi;
   }
   return true;

rollback:
   while (at > start) {
      struct lco_instr *added = builder->block->instructions[--at];
      lco_block_remove_instr_at(builder->block, at);
      free(added);
   }
   builder->program->sgpr_count = old_sgprs;
   builder->program->vgpr_count = old_vgprs;
   return false;
}

static bool
transfer_failure(const struct lco_program *program, const char *name, char *error, size_t error_size)
{
   if (error && error_size) {
      if (program->failure == LCO_FAILURE_SGPR_EXHAUSTED || program->failure == LCO_FAILURE_VGPR_EXHAUSTED)
         snprintf(error, error_size, "no unused %s for a parallel copy cycle in %s",
                  program->failure == LCO_FAILURE_SGPR_EXHAUSTED ? "SGPR" : "VGPR", name);
      else
         snprintf(error, error_size, "failed to lower %s", name);
   }
   return false;
}

static bool
expand_parallel_copies(struct lco_program *program, char *error, size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];

      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];

         if (info->is_ssa_parallel_copy) {
            unsigned width = info->def_group_size;
            if (width > LCO_MAX_DEF_GROUP_SIZE || width != instr->num_defs ||
                width != instr->num_srcs)
               return false;
            struct lco_phi_transfer moves[LCO_MAX_DEF_GROUP_SIZE];
            for (unsigned w = 0; w < width; ++w)
               moves[w] = (struct lco_phi_transfer){
                  .words = 1, .dst = {instr->defs[w]}, .src = {instr->srcs[w]},
               };
            struct lco_builder builder = lco_builder_init(program, block);
            size_t before = block->instruction_count;
            if (!lco_emit_physical_transfers(&builder, i, moves, width, instr->gate,
                                             instr->is_phi_transfer))
               return transfer_failure(program, info->name, error, error_size);
            i += block->instruction_count - before;
            lco_block_remove_instr_at(block, i--);
            free(instr);
         }
      }
   }

   return true;
}

/* Select the machine operation after the uniformity check. */
static enum lco_opcode
copy_opcode(const struct lco_instr *copy)
{
   const struct lco_index dst = copy->defs[0], src = copy->srcs[0];
   if (dst.reg_class == LCO_REG_LANE_MASK) {
      if (src.reg_class == LCO_REG_LANE_MASK)
         return LCO_OPCODE_S_MOV_B32;
      return LCO_OPCODE_V_CMP_LG_I32;
   }
   if (dst.reg_class == LCO_REG_VGPR)
      return LCO_OPCODE_V_MOV_B32;
   if (src.reg_class == LCO_REG_VGPR)
      return LCO_OPCODE_V_FIRSTV2S_B32;
   return src.kind == LCO_INDEX_CONSTANT ? LCO_OPCODE_S_MOV_IMM_B32 : LCO_OPCODE_S_MOV_B32;
}

static bool
lower_copies(struct lco_program *program, char *error, size_t error_size)
{
   struct lco_post_ra_liveness *live = NULL;
   bool reads_scc = false, clobber = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      const struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         const struct lco_instr *ins = block->instructions[i];
         reads_scc |= lco_instr_reads_scc(ins);
         if (ins->opcode == LCO_OPCODE_P_COPY)
            clobber |= lco_opcode_infos[copy_opcode(ins)].scc_clobber;
      }
   }
   if (reads_scc && clobber && !lco_post_ra_liveness_build(program, &live, error, error_size)) {
      program->failure = LCO_FAILURE_OUT_OF_MEMORY;
      return false;
   }

   bool ok = false;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      struct lco_builder builder = lco_builder_init(program, block);
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *copy = block->instructions[i];
         if (copy->opcode != LCO_OPCODE_P_COPY)
            continue;
         const struct lco_index dst = copy->defs[0], src = copy->srcs[0];
         if (dst.reg_class == LCO_REG_SCC && src.reg_class == LCO_REG_VGPR) {
            if (error && error_size)
               snprintf(error, error_size, "cross-class copy from VGPR to SCC is not supported");
            goto done;
         }
         const enum lco_opcode op = copy_opcode(copy);
         if (live && dst.reg_class != LCO_REG_SCC && lco_opcode_infos[op].scc_clobber &&
             !lco_post_ra_liveness_reg_is_dead_after(live, b, i, lco_scc())) {
            struct copy_registers regs = {0};
            reserve_copy_operand(&regs, dst);
            const struct lco_index saved = copy_scratch(&builder, i, LCO_REG_SGPR, &regs);
            if (saved.kind == LCO_INDEX_UNDEF) {
               transfer_failure(program, "live SCC preservation", error, error_size);
               goto done;
            }
            const struct lco_index scc = lco_scc();
            const struct lco_index save[] = {lco_constant(1), lco_constant(0), scc};
            const struct lco_index restore[] = {saved, lco_constant(0)};
            if (!lco_builder_insert_at(&builder, i, LCO_OPCODE_S_SELECT_B32, 1, &saved, 3, save) ||
                !lco_builder_insert_at(&builder, i + 2, LCO_OPCODE_S_CMP_IMM_NE_U32, 1, &scc, 2, restore)) {
               program->failure = builder.error == LCO_BUILDER_OUT_OF_MEMORY ?
                                  LCO_FAILURE_OUT_OF_MEMORY : LCO_FAILURE_INVALID_IR;
               goto done;
            }
            i += 2;
         }
         copy->opcode = op;
         if (op == LCO_OPCODE_V_CMP_LG_I32)
            lco_instr_set_src(copy, 1, lco_constant(0));
      }
   }
   ok = true;
done:
   lco_post_ra_liveness_finish(live);
   return ok;
}

bool
lco_eliminate_ssa(struct lco_program *program, char *error, size_t error_size)
{
   if (!program) {
      if (error && error_size)
         snprintf(error, error_size, "program is NULL");
      return false;
   }
   if (!lco_lower_physical_phis(program))
      return transfer_failure(program, "p_phi", error, error_size);
   return expand_parallel_copies(program, error, error_size) &&
          lco_check_uniform_copies(program, error, error_size) &&
          lower_copies(program, error, error_size);
}
