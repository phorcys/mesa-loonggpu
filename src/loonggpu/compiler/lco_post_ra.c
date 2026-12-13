/*
 * Copyright 2026 LoongGPU contributors
 * SPDX-License-Identifier: MIT
 */

#include "lco_flags.h"
#include "lco_debug.h"
#include "lco_effects.h"
#include "lco_post_ra.h"

#include "lco_alloc.h"
#include "lco_post_ra_liveness.h"
#include "lco_ra_internal.h"

#include <stdio.h>
#include <string.h>

static bool
lco_is_register_move(const struct lco_instr *instr)
{
   if (!((instr->opcode == LCO_OPCODE_S_MOV_B32 ||
          instr->opcode == LCO_OPCODE_V_MOV_B32) &&
         instr->num_defs == 1 && instr->num_srcs == 1))
      return false;
   /* A modified source makes the move a real operation, not a copy: the 11-bit
    * vector selector carries the sign bits (clear = 0x200, flip = 0x400), so
    * `v_mov_b32 v5, -v5` computes `v5 = -v5` rather than an identity.  Both
    * users of this predicate would otherwise delete the modifier: the identity
    * check drops the move outright, and the coalescer rewrites the producer's
    * definition to the destination and drops the sign with it. */
   return instr->srcs[0].modifiers == 0;
}

/* A move whose destination and source are the same physical register.  After
 * register allocation the two operands are fixed indices, so the identity is
 * visible without asking the allocator. */
static bool
lco_is_identity_move(const struct lco_instr *instr)
{
   if (!lco_is_register_move(instr))
      return false;
   const struct lco_index def = instr->defs[0];
   const struct lco_index src = instr->srcs[0];
   return def.kind == LCO_INDEX_FIXED && src.kind == LCO_INDEX_FIXED &&
          def.reg_class == src.reg_class && def.value == src.value;
}

/* The block an unconditional branch targets, or SIZE_MAX when the instruction
 * is not one, or the target is not a constant block index. */
static size_t
lco_branch_target(const struct lco_instr *instr)
{
   if (instr->opcode != LCO_OPCODE_B || instr->num_srcs < 1 ||
       instr->srcs[0].kind != LCO_INDEX_CONSTANT)
      return SIZE_MAX;
   return instr->srcs[0].value;
}

/* The first block after @block that carries an instruction, or SIZE_MAX when
 * there is none.  The layout emits blocks in index order and an empty block
 * contributes no bytes, so this is exactly where the fall-through path lands
 * after walking the empty blocks that follow. */
static size_t
lco_next_emitted_block(const struct lco_program *program, size_t block)
{
   for (size_t t = block + 1; t < program->block_count; ++t)
      if (program->blocks[t]->instruction_count)
         return t;
   return SIZE_MAX;
}

/* The block a branch targets, or SIZE_MAX.  `b` names its target in srcs[0];
 * cb/czb keep the predicate there and name the target in srcs[1]. */
static size_t
lco_any_branch_target(const struct lco_instr *instr)
{
   switch (instr->opcode) {
   case LCO_OPCODE_B:
      return lco_branch_target(instr);
   case LCO_OPCODE_CB:
   case LCO_OPCODE_CZB:
      if (instr->num_srcs < 2 || instr->srcs[1].kind != LCO_INDEX_CONSTANT)
         return SIZE_MAX;
      return instr->srcs[1].value;
   default:
      return SIZE_MAX;
   }
}

/* The selector field names a lane-mask register: `pj2 = N` makes the hardware
 * read p<N> as the instruction's lane mask, which is a *use* of that register
 * even though no source operand mentions it.  Coalescing a move away from a
 * register that the selector still names silently miscompiles the shader: the
 * gated instructions then read whatever that register held before. */
static bool
lco_post_ra_pj2_reads(const struct lco_instr *instr, struct lco_index reg)
{
   return reg.kind == LCO_INDEX_FIXED &&
          reg.reg_class == LCO_REG_LANE_MASK &&
          reg.value >= LCO_PREDICATE_BASE &&
          reg.value < LCO_PREDICATE_END &&
          lco_instr_physical_gate(instr) == (int)(reg.value - LCO_PREDICATE_BASE);
}

static bool
lco_post_ra_reads_reg(const struct lco_instr *instr, struct lco_index reg)
{
   if (lco_post_ra_pj2_reads(instr, reg))
      return true;
   if (lco_post_ra_instr_reads_implicitly(instr, reg))
      return true;
   for (unsigned s = 0; s < instr->num_srcs; ++s) {
      if (lco_post_ra_same_register(instr->srcs[s], reg))
         return true;
   }
   return false;
}

static bool
lco_post_ra_writes_reg(const struct lco_instr *instr, struct lco_index reg)
{
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d) {
      if (lco_post_ra_same_register(lco_instr_write_operand(instr, d), reg))
         return true;
   }
   return false;
}

/* The def slot of @reg, or -1. */
static int
lco_post_ra_def_slot(const struct lco_instr *instr, struct lco_index reg)
{
   for (unsigned d = 0; d < instr->num_defs; ++d) {
      if (lco_post_ra_same_register(instr->defs[d], reg))
         return (int)d;
   }
   return -1;
}

/* Is the instruction's destination free to rewrite?  A grouped destination is
 * an aligned consecutive run the packer checks, so such instructions never
 * coalesce.  The only two-def form accepted here is the VOP2 carry pair, whose
 * second def is the comparison mask rather than a member of a register run. */
/* A lane-ALU instruction reads every source before it writes the definition,
 * so rewriting it to write one of its own sources is the same shape the ISA
 * already gives a two-address opcode.  The generic guard below refuses the
 * case outright, which is why a three-source v_fma never coalesces with the
 * tuple store that follows it and the value is gathered with moves instead. */
static bool
lco_post_ra_producer_may_alias_source(const struct lco_instr *producer)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[producer->opcode];
   return producer->num_defs == 1 && info->two_address_src < 0 &&
          info->def_group_size <= 1 &&
          lco_format_is_lane_alu_table[info->format];
}

static bool
lco_post_ra_def_is_free(const struct lco_instr *instr)
{
   /* A two-address form (v_mac_f32: source 2 must alias the destination) cannot
    * have its destination rewritten: the aliasing source would keep the old
    * register and the post-RA validator reports "two-address source 2 of
    * v_mac_f32 does not alias its destination". */
   if (instr->num_defs >= 1 && lco_post_ra_reads_reg(instr, instr->defs[0]))
      return false;
   if (instr->num_defs == 1)
      return true;
   return instr->num_defs == 2 &&
          instr->defs[1].reg_class == LCO_REG_LANE_MASK &&
          instr->defs[0].reg_class == LCO_REG_VGPR;
}

/* The copy may only take over the producer's definition when both run under
 * the same mask: the producer writes the value on the lanes its mask selects
 * and the copy hands it to the lanes *its* mask selects, so folding them gives
 * the lanes the copy's mask excludes a value they never had.
 *
 * Reject a changed predicate even if the producer and copy name the same slot.
 * The producer reads its gate before its own definitions take effect. */
static bool
lco_post_ra_masks_comparable(const struct lco_instr *producer,
                             const struct lco_instr *copy,
                             const size_t *last_change, size_t producer_at)
{
   const int gate = lco_instr_physical_gate(copy);
   if (gate != lco_instr_physical_gate(producer))
      return false;
   return gate < 0 || (gate < LCO_PREDICATE_COUNT &&
                       last_change[gate] <= producer_at);
}

/* Copy coalescing after SSA destruction.
 *
 * A p_parallelcopy2 becomes two real moves once SSA is eliminated, and the
 * moves exist only because the pair the packer requires is a different
 * register run from the run the producer happened to write.  Every 64-bit
 * global address pays two of them for its aligned pair, and a 64-bit store
 * pays two more for its data pair.
 *
 * When the moved value was written by a single unconstrained instruction in
 * the same block, nothing read the destination in between, and nothing reads
 * the source again before it is redefined, the producer can write the
 * destination directly and the move disappears. */
static bool
lco_post_ra_coalesce(struct lco_program *program, char *error,
                     size_t error_size)
{
   uint32_t *last_write = malloc(LCO_POST_RA_REG_SLOTS * sizeof(*last_write));
   uint32_t *last_read = malloc(LCO_POST_RA_REG_SLOTS * sizeof(*last_read));
   if (!last_write || !last_read) {
      free(last_write);
      free(last_read);
      if (error && error_size)
         snprintf(error, error_size, "out of memory");
      return false;
   }
   /* The per-block tables answer "has anything touched this register since
    * its definition inside this block"; whether the value is still wanted
    * anywhere is a CFG question, which the liveness facts answer. */
   struct lco_post_ra_liveness *liveness = NULL;
   if (!lco_post_ra_liveness_build(program, &liveness, error, error_size)) {
      free(last_write);
      free(last_read);
      return false;
   }

   /* Diagnostic (LCO_POST_RA_COALESCE_STATS=1): which test keeps a pair copy
    * alive. */
   const bool stats = lco_flag_value(LCO_FLAG_POST_RA_COALESCE_STATS) != NULL;
   unsigned seen = 0, no_slot = 0, no_def = 0, src_read = 0, dst_used = 0;
   unsigned no_slot_in_producer = 0, src_alive = 0, producer_busy = 0;
   unsigned mask_mismatch = 0;
   unsigned coalesced_count = 0;

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      size_t last_change[LCO_PREDICATE_COUNT] = {0};
      for (unsigned slot = 0; slot < LCO_POST_RA_REG_SLOTS; ++slot) {
         last_write[slot] = UINT32_MAX;
         last_read[slot] = UINT32_MAX;
      }
      for (size_t i = 0; i < block->instruction_count;) {
         struct lco_instr *instr = block->instructions[i];
         bool coalesced = false;
         if (lco_is_register_move(instr) && !lco_tp4_prefix_block(program, block, i) &&
             (!lco_instr_defines_scc(instr) ||
              lco_post_ra_liveness_reg_is_dead_after(liveness, b, i, lco_scc()))) {
            if (lco_is_identity_move(instr)) {
               lco_block_remove_instr_at(block, i);
               lco_free(instr);
               continue;
            }
            ++seen;
            const struct lco_index dst = instr->defs[0];
            const struct lco_index src = instr->srcs[0];
            const unsigned dst_slot = lco_post_ra_reg_slot(dst);
            const unsigned src_slot = lco_post_ra_reg_slot(src);
            /* A cross-class move (v_mov_b32 VGPR <- SGPR) is a real
             * conversion, not a pair copy; the producer cannot write the
             * other file. */
            if (dst_slot == UINT32_MAX || src_slot == UINT32_MAX ||
                dst_slot == src_slot || dst.reg_class != src.reg_class ||
                dst.reg_class == LCO_REG_LANE_MASK) {
               ++no_slot;
            } else {
               const uint32_t def_at = last_write[src_slot];
               /* "Never" is UINT32_MAX, so each "nothing happened since the
                * definition" test has to accept it explicitly. */
               const bool src_unread_since =
                  last_read[src_slot] == UINT32_MAX ||
                  last_read[src_slot] <= def_at;
               const bool dst_untouched =
                  (last_write[dst_slot] == UINT32_MAX ||
                   last_write[dst_slot] < def_at) &&
                  (last_read[dst_slot] == UINT32_MAX ||
                   last_read[dst_slot] <= def_at);
               if (def_at == UINT32_MAX || def_at >= i) {
                  ++no_def;
               } else if (!src_unread_since) {
                  ++src_read;
               } else if (!dst_untouched) {
                  ++dst_used;
               } else {
                  struct lco_instr *producer = block->instructions[def_at];
                  const int slot = lco_post_ra_def_slot(producer, src);
                  /* The source has to stay dead: a read after this move and
                   * before any redefinition would see the value the producer
                   * no longer writes. */
                  if (slot < 0 || producer->defs[slot].reg_class != dst.reg_class) {
                     ++no_slot_in_producer;
                  } else if (!lco_post_ra_masks_comparable(producer, instr,
                                                            last_change, def_at)) {
                     ++mask_mismatch;
                  } else if (!lco_post_ra_liveness_reg_is_dead_after(
                                liveness, b, i, src)) {
                     ++src_alive;
                  } else if (!lco_post_ra_def_is_free(producer) ||
                             lco_post_ra_writes_reg(producer, dst) ||
                             (lco_post_ra_reads_reg(producer, dst) &&
                              !lco_post_ra_producer_may_alias_source(
                                 producer))) {
                     ++producer_busy;
                  } else {
                     ++coalesced_count;
                     producer->defs[slot] = dst;
                     last_write[dst_slot] = def_at;
                     last_write[src_slot] = UINT32_MAX;
                     lco_free(instr);
                     memmove(&block->instructions[i],
                             &block->instructions[i + 1],
                             (block->instruction_count - i - 1) *
                                sizeof(*block->instructions));
                     --block->instruction_count;
                     coalesced = true;
                  }
               }
            }
         }
         if (coalesced)
            continue;
         for (unsigned d = 0; d < instr->num_defs; ++d) {
            const unsigned slot = lco_post_ra_reg_slot(instr->defs[d]);
            if (slot != UINT32_MAX)
               last_write[slot] = (uint32_t)i;
         }
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            struct lco_index reg = lco_instr_read_operand(instr, s);
            const unsigned width = MAX2(1, lco_descriptor_width(instr, s));
            for (unsigned word = 0; word < width; ++word, ++reg.value) {
               const unsigned slot = lco_post_ra_reg_slot(reg);
               if (slot != UINT32_MAX)
                  last_read[slot] = (uint32_t)i;
            }
         }
         /* The selector's slot is read too (see lco_post_ra_pj2_reads). */
         const unsigned writes = lco_instr_predicate_writes(instr);
         for (unsigned p = 0; p < LCO_PREDICATE_COUNT; ++p) {
            if (writes & (1u << p))
               last_change[p] = i + 1;
         }
         if (lco_instr_physical_gate(instr) >= 0 && lco_gate_selector(instr) < LCO_PREDICATE_COUNT) {
            const struct lco_index slot_reg = {
               .kind = LCO_INDEX_FIXED,
               .reg_class = LCO_REG_LANE_MASK,
               .value = LCO_PREDICATE_BASE + lco_gate_selector(instr),
            };
            const unsigned slot = lco_post_ra_reg_slot(slot_reg);
            if (slot != UINT32_MAX)
               last_read[slot] = (uint32_t)i;
         }
         ++i;
      }
   }
   if (stats)
      fprintf(stderr,
              "post-ra coalesce: seen=%u coalesced=%u no_slot=%u no_def=%u "
              "src_read=%u dst_used=%u producer_slot=%u mask_mismatch=%u "
              "src_alive=%u producer_busy=%u\n",
              seen, coalesced_count, no_slot, no_def, src_read, dst_used,
              no_slot_in_producer, mask_mismatch, src_alive, producer_busy);
   lco_post_ra_liveness_finish(liveness);
   free(last_write);
   free(last_read);
   return true;
}

/* Do two indices name the same register? */
static bool
lco_post_ra_index_same(struct lco_index a, struct lco_index b)
{
   return a.kind == b.kind && a.value == b.value &&
          a.reg_class == b.reg_class;
}

/* Source modifiers apply ABS first and NEG second. Compose the two sign bits
 * as bit-pattern operations, preserving the same order as the hardware. */
static bool
lco_post_ra_compose_modifiers(struct lco_index source, uint8_t outer,
                              struct lco_index *replacement)
{
   const unsigned both = LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG;
   if (source.modifiers > both || outer > both)
      return false;

   if (outer == LCO_SRC_MOD_ABS) {
      source.modifiers = LCO_SRC_MOD_ABS;
   } else if (outer == LCO_SRC_MOD_NEG) {
      switch (source.modifiers) {
      case 0: source.modifiers = LCO_SRC_MOD_NEG; break;
      case LCO_SRC_MOD_NEG: source.modifiers = 0; break;
      case LCO_SRC_MOD_ABS: source.modifiers = both; break;
      case LCO_SRC_MOD_ABS | LCO_SRC_MOD_NEG:
         source.modifiers = LCO_SRC_MOD_ABS;
         break;
      }
   } else if (outer == both) {
      source.modifiers = both;
   }
   *replacement = source;
   return true;
}

/* Remove the instruction at @index, keeping the block dense. */
static void
lco_post_ra_remove_at(struct lco_block *block, size_t index)
{
   lco_free(block->instructions[index]);
   memmove(&block->instructions[index], &block->instructions[index + 1],
           (block->instruction_count - index - 1) * sizeof(*block->instructions));
   --block->instruction_count;
}


/* SSA destruction can copy a select's old destination to scratch:
 *
 *    r = v_mov_b32 d
 *    d = v_select_b32 s, r, m
 *
 * The select may read d directly when both instructions use the same mask and
 * no intervening access changes either value. Compose the copy's and use's
 * source modifiers when replacing r. The dead-copy sweep removes the copy
 * once no other reader needs it.
 *
 * A select reading d on both arms is an identity only without modifiers.
 */
static void
lco_post_ra_fold_self_copies(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (instr->opcode != LCO_OPCODE_V_SELECT_B32 || instr->num_defs != 1 ||
             instr->num_srcs != 3)
            continue;
         const struct lco_index dest = instr->defs[0];
         if (dest.kind != LCO_INDEX_FIXED || dest.reg_class != LCO_REG_VGPR)
            continue;
         /* The copy may feed either data source; the selector word is
          * srcs[2]. */
         int slot = -1;
         struct lco_index replacement = {0};
         for (unsigned s = 0; s < 2; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (lco_post_ra_index_same(src, dest))
               continue;
            size_t j = i;
            while (j-- > 0) {
               const struct lco_instr *prev = block->instructions[j];
               if (lco_post_ra_writes_reg(prev, src) ||
                   (lco_instr_predicate_writes(prev) & (1u << lco_gate_selector(instr))))
                  break;
               if (lco_post_ra_reads_reg(prev, src))
                  break;
            }
            if (j >= i)
               continue;
            const struct lco_instr *copy = block->instructions[j];
            if (copy->opcode != LCO_OPCODE_V_MOV_B32 || lco_tp4_prefix_block(program, block, j) ||
                copy->num_defs != 1 ||
                copy->num_srcs != 1 ||
                (copy->gate.kind == LCO_INDEX_UNDEF) !=
                   (instr->gate.kind == LCO_INDEX_UNDEF) ||
                lco_gate_selector(copy) != lco_gate_selector(instr) ||
                !lco_post_ra_index_same(copy->defs[0], src) ||
                !lco_post_ra_index_same(copy->srcs[0], dest))
               continue;
            bool clean = true;
            for (size_t k = j + 1; k < i && clean; ++k) {
               const struct lco_instr *between = block->instructions[k];
               clean = !(lco_instr_predicate_writes(between) & (1u << lco_gate_selector(instr))) &&
                       !lco_post_ra_writes_reg(between, dest) &&
                       !lco_post_ra_writes_reg(between, src) &&
                       !lco_post_ra_reads_reg(between, src);
            }
            if (clean && lco_post_ra_compose_modifiers(copy->srcs[0], src.modifiers,
                                                       &replacement))
               slot = (int)s;
         }
         if (slot < 0)
            continue;
         if (!lco_instr_set_src(instr, (unsigned)slot, replacement))
            continue;
         /* Reading the destination with a sign modifier still changes it. */
         if (lco_post_ra_index_same(instr->srcs[0], instr->srcs[1]) &&
             !instr->srcs[0].modifiers && !instr->srcs[1].modifiers) {
            lco_post_ra_remove_at(block, i);
            --i;
         }
      }
   }
}


/* Whether a source position of @instr accepts an inline constant.
 *
 * VOP1/VOP2 only allow one on source 0 (source 1 always names a register);
 * VOP3 allows it on any data source, but its selector word - the third source
 * of v_select_b32 - names a lane mask and must stay a register. */
static bool
lco_post_ra_source_takes_constant(const struct lco_instr *instr, unsigned slot)
{
   const enum lco_format format = lco_opcode_infos[instr->opcode].format;
   if (format == LCO_FORMAT_VOP3)
      return true;
   if (format == LCO_FORMAT_VOP3_SELECT)
      return slot < 2;
   if (format == LCO_FORMAT_VOP1 || format == LCO_FORMAT_VOP2 ||
       format == LCO_FORMAT_VOP2_CARRY ||
       format == LCO_FORMAT_VOP2_CARRY_IN)
      return slot == 0;
   return false;
}


/* Read a source that only holds a materialised constant as the constant.
 *
 * The selector materialises every constant into a register because a VOP2
 * source 1 cannot hold one, but a merge's zero - the value a phi starts from -
 * is written once and read once by a v_select_b32, which is VOP3 and can name
 * the constant directly.
 *
 * The fold needs the copy to be unmasked (a gated write leaves the lanes
 * outside its mask holding something else), the immediate to be one the encoder
 * can spell (lco_vop_constant_selector), and the register to have this consumer
 * as its only reader up to its next definition.  The copy itself is left to the
 * dead-copy sweep below. */
/* Returns the number of sources it folded: the caller only has to rebuild the
 * analysis when this is non-zero. */
static unsigned
lco_post_ra_fold_immediates(struct lco_program *program,
                            const struct lco_post_ra_liveness *liveness)
{
   unsigned folded = 0;
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count; ++i) {
         struct lco_instr *instr = block->instructions[i];
         if (lco_tp4_prefix_block(program, block, i))
            continue;
         for (unsigned s = 0; s < instr->num_srcs; ++s) {
            const struct lco_index src = instr->srcs[s];
            if (src.kind != LCO_INDEX_FIXED ||
                src.reg_class != LCO_REG_VGPR ||
                !lco_post_ra_source_takes_constant(instr, s))
               continue;
            size_t j = i;
            while (j-- > 0) {
               const struct lco_instr *prev = block->instructions[j];
               if (lco_post_ra_writes_reg(prev, src) ||
                   (lco_instr_predicate_writes(prev) & (1u << lco_gate_selector(instr))))
                  break;
               if (lco_post_ra_reads_reg(prev, src))
                  break;
            }
            if (j >= i)
               continue;
            const struct lco_instr *copy = block->instructions[j];
            if (copy->opcode != LCO_OPCODE_V_MOV_IMM_B32 || copy->num_defs != 1 ||
                copy->num_srcs != 1 ||
                lco_instr_physical_gate(copy) != lco_instr_physical_gate(instr) ||
                !lco_post_ra_index_same(copy->defs[0], src) ||
                copy->srcs[0].kind != LCO_INDEX_CONSTANT)
               continue;
            if (!lco_vop_constant_selector(copy->srcs[0].value, NULL))
               continue;
            /* Exactly one reader, and it is this instruction. */
            unsigned readers = 0;
            bool other_reader = false;
            for (size_t k = j + 1; k < block->instruction_count; ++k) {
               const struct lco_instr *next = block->instructions[k];
               if (lco_post_ra_writes_reg(next, src))
                  break;
               if (lco_post_ra_reads_reg(next, src)) {
                  ++readers;
                  if (k != i)
                     other_reader = true;
               }
            }
            if (readers != 1 || other_reader)
               continue;
            /* The scan above only sees this block.  The value has to be dead
             * after the consumer as well, or a successor block still reads the
             * register the copy defines. */
            if (!lco_post_ra_liveness_reg_is_dead_after(liveness, b, i, src))
               continue;
            struct lco_index replacement;
            if (!lco_post_ra_compose_modifiers(copy->srcs[0], src.modifiers, &replacement) ||
                !lco_instr_set_src(instr, s, replacement))
               continue;
            ++folded;
         }
      }
   }
   return folded;
}

/* Repeated tuple padding often survives allocation. Scan before building
 * liveness: deleting a redundant write makes its previous definition live. */
static void
lco_drop_repeated_literals(struct lco_program *program)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 1; i < block->instruction_count; ++i) {
         const struct lco_instr *mov = block->instructions[i];
         if (mov->opcode != LCO_OPCODE_V_MOV_IMM_B32 || mov->is_memory_fence ||
             mov->defs[0].kind != LCO_INDEX_FIXED || mov->srcs[0].kind != LCO_INDEX_CONSTANT ||
             lco_instr_in_schedule_bundle(program, block, i))
            continue;
         for (size_t j = i; j > 0 && i - j < 24;) {
            const struct lco_instr *prev = block->instructions[--j];
            if (lco_instr_in_schedule_bundle(program, block, j) ||
                lco_instr_predicate_writes(prev) || prev->is_memory_fence ||
                lco_opcode_infos[prev->opcode].is_terminator)
               break;
            if (!lco_post_ra_writes_reg(prev, mov->defs[0]))
               continue;
            if (prev->opcode == mov->opcode &&
                lco_instr_physical_gate(prev) == lco_instr_physical_gate(mov) &&
                lco_post_ra_index_same(prev->srcs[0], mov->srcs[0]) &&
                prev->srcs[0].modifiers == mov->srcs[0].modifiers &&
                prev->result_scale == mov->result_scale &&
                prev->clamp_result == mov->clamp_result)
               lco_post_ra_remove_at(block, i--);
            break;
         }
      }
   }
}

/* Copies whose destination is dead on every path cost an instruction and a
 * register for nothing.  The allocator leaves them behind whenever the coalesce
 * above cannot fold a copy into its producer, and the self-copy fold creates
 * them by construction (the merged value now reads its own register). */
static bool
lco_post_ra_drop_dead_copies(struct lco_program *program,
                             const struct lco_post_ra_liveness *liveness,
                             char *error, size_t error_size)
{
   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      /* Descending, so removing an instruction never moves one this loop has
       * still to visit, and the liveness indices stay valid for the queries
       * below. */
      for (size_t i = block->instruction_count; i-- > 0;) {
         const struct lco_instr *instr = block->instructions[i];
         /* Scalar copies matter too: a mask install (p1 = s_mov_b32 s5) whose
          * slot no instruction selects is as dead as a vector copy. */
         if ((instr->opcode != LCO_OPCODE_V_MOV_B32 &&
              instr->opcode != LCO_OPCODE_V_MOV_IMM_B32 &&
              instr->opcode != LCO_OPCODE_S_MOV_B32) ||
             instr->num_defs != 1 || instr->num_srcs != 1 ||
             lco_tp4_prefix_block(program, block, i))
            continue;
         /* Spill lowering has consumed the launch capture. WQM still
          * requires its leading capture/expand pair. A scalar copy can
          * independently supply the live condition code. */
         if ((instr->is_entry_capture && program->uses_wqm) ||
             (lco_instr_defines_scc(instr) &&
              !lco_post_ra_liveness_reg_is_dead_after(liveness, b, i, lco_scc())))
            continue;
         const struct lco_index dest = instr->defs[0];
         if (dest.kind != LCO_INDEX_FIXED)
            continue;
         /* A lane-mask install is control state, not data: every instruction
          * after it runs under the mask it installs, so no static use count can
          * call it dead.  Dropping the mask restore after a guarded emit
          * ("p124 = s_mov_b32 s2") leaves the rest of the shader running under
          * the guarded block's mask. */
         if (dest.reg_class == LCO_REG_LANE_MASK &&
             dest.value == LCO_EXEC_MASK_REGISTER)
            continue;
         if (!lco_post_ra_liveness_reg_is_dead_after(liveness, b, i, dest))
            continue;
         lco_post_ra_remove_at(block, i);
      }
   }
   /* The caller owns the analysis: it is shared with the immediate fold. */
   return true;
}


bool
lco_post_ra_simplify(struct lco_program *program, bool optimize_copies,
                     char *error, size_t error_size)
{
   if (!program) {
      if (error && error_size)
         snprintf(error, error_size, "no program");
      return false;
   }

   if (!lco_post_ra_coalesce(program, error, error_size))
      return false;
   if (optimize_copies) {
      lco_post_ra_fold_self_copies(program);
      lco_drop_repeated_literals(program);
      struct lco_post_ra_liveness *liveness = NULL;
      if (!lco_post_ra_liveness_build(program, &liveness, error, error_size))
         return false;
      const unsigned folded = lco_post_ra_fold_immediates(program, liveness);
      /* The fold only drops reads, so the analysis stays sound - but it would
       * go on believing a read that no longer exists and keep a copy that is
       * now dead.  It fires so rarely (the corpus never does) that rebuilding
       * on the path that fired costs nothing.
       *
       * It costs 0.7 ms of the 9.5 ms post-ra total and finds nothing in the
       * corpus, but its two candidates are correctly declined rather than
       * missed: 3.0 and 0.25 have no VOP inline encoding.  Keep it - deleting
       * a correct fold to save 0.7 ms is the wrong trade. */
      if (folded) {
         lco_post_ra_liveness_finish(liveness);
         if (!lco_post_ra_liveness_build(program, &liveness, error, error_size))
            return false;
      }
      const bool swept = lco_post_ra_drop_dead_copies(program, liveness, error,
                                                      error_size);
      lco_post_ra_liveness_finish(liveness);
      if (!swept)
         return false;
   }

   for (size_t b = 0; b < program->block_count; ++b) {
      struct lco_block *block = program->blocks[b];
      for (size_t i = 0; i < block->instruction_count;) {
         struct lco_instr *instr = block->instructions[i];
         const bool last = i + 1 == block->instruction_count;
         /* A branch whose two exits are the same block changes nothing: the
          * taken edge lands on the target, and the fall-through path walks the
          * empty blocks that follow and lands there too.  cb/czb are included
          * because "not jumping" is the same walk, whatever pj2 gates them;
          * the target-equality test is what keeps a real conditional branch.
          *
          * This is what leaves `czb pN, 0x0` behind in the mask corpus: the
          * mask emitter closes a region with a branch to the region's natural
          * successor, and the block between them is empty (WP-02d; measured
          * 200 of the 400 czb in mask_depth200 carrying offset 0). */
         const size_t target = last ? lco_any_branch_target(instr) : SIZE_MAX;
         const bool fallthrough =
            target != SIZE_MAX && target == lco_next_emitted_block(program, b);
         if (!fallthrough) {
            ++i;
            continue;
         }
         lco_free(instr);
         memmove(&block->instructions[i], &block->instructions[i + 1],
                 (block->instruction_count - i - 1) *
                    sizeof(*block->instructions));
         --block->instruction_count;
      }
   }
   return true;
}
