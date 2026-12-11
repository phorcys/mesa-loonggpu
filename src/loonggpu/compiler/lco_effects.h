/* Copyright 2026 LoongGPU contributors */
/* SPDX-License-Identifier: MIT */

#ifndef LCO_EFFECTS_H
#define LCO_EFFECTS_H

#include "lco_ir.h"

/* TP4 applies to the following machine word, even across a block label. */
static inline struct lco_block *
lco_tp4_prefix_block(const struct lco_program *program, const struct lco_block *block,
                     size_t at)
{
   size_t b = block->index;
   while (!at && b)
      at = program->blocks[--b]->instruction_count;
   return at && program->blocks[b]->instructions[at - 1]->opcode == LCO_OPCODE_PREFIX_TP4
             ? program->blocks[b] : NULL;
}

static inline bool
lco_instr_in_schedule_bundle(const struct lco_program *program, const struct lco_block *block,
                             size_t at)
{
   const struct lco_instr *instr = block->instructions[at];
   return instr->phi_swap_bundle || instr->opcode == LCO_OPCODE_PREFIX_TP4 ||
          lco_tp4_prefix_block(program, block, at);
}

static inline bool
lco_instr_reads_private_record(const struct lco_instr *instr)
{
   return instr->is_invariant_load && instr->opcode == LCO_OPCODE_LOAD_S_FLAT_W4;
}

/* Divide the final workgroup allocation into at most 64 equal power-of-two
 * regions. Rounding outwards can add dependencies at a region boundary. */
static inline uint64_t
lco_lds_regions(const struct lco_instr *instr, unsigned region_shift)
{
   if (!instr->lds_bytes)
      return UINT64_MAX;
   const uint64_t last_byte = (uint64_t)instr->lds_offset + instr->lds_bytes - 1;
   unsigned first = instr->lds_offset >> region_shift;
   uint64_t last = last_byte >> region_shift;
   if (last >= 64)
      return UINT64_MAX;
   return BITFIELD64_RANGE(first, last - first + 1);
}

static inline unsigned
lco_lds_region_shift(unsigned shared_size)
{
   return MAX2(6, util_logbase2_ceil(MAX2(1u, shared_size))) - 6;
}

static inline bool
lco_instr_has_external_effect(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   /* Selection proves that the driver staged the entire four-word record.
    * Its fetch has no observable effect when every result word is dead. */
   return (info->mem_kind != LCO_MEM_NONE && !lco_instr_reads_private_record(instr)) || info->is_terminator ||
          info->stream_effect != LCO_STREAM_NONE;
}

static inline bool
lco_instr_reads_carry_implicitly(const struct lco_instr *instr)
{
   return instr->opcode == LCO_OPCODE_S_ADDC_IMM_U32 ||
          instr->opcode == LCO_OPCODE_S_SUBB_IMM_U32 ||
          instr->opcode == LCO_OPCODE_S_SUBBREV_IMM_U32;
}

static inline bool
lco_instr_reads_fixed_scc(const struct lco_instr *instr)
{
   if (lco_instr_reads_carry_implicitly(instr))
      return true;
   for (unsigned i = 0; i < instr->num_srcs; ++i)
      if (instr->srcs[i].kind == LCO_INDEX_FIXED && instr->srcs[i].reg_class == LCO_REG_SCC)
         return true;
   return false;
}

/* An implicit SCC result and an explicit SCC destination define the same
 * one-word resource. A read/write instruction consumes the preceding value. */
static inline bool
lco_instr_reads_scc(const struct lco_instr *instr)
{
   if (lco_instr_reads_carry_implicitly(instr))
      return true;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      if (instr->srcs[s].kind != LCO_INDEX_CONSTANT &&
          instr->srcs[s].reg_class == LCO_REG_SCC)
         return true;
   return false;
}

static inline bool
lco_instr_defines_scc(const struct lco_instr *instr)
{
   if (lco_opcode_infos[instr->opcode].scc_clobber)
      return true;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class == LCO_REG_SCC)
         return true;
   return false;
}

/* siowrrot encodes the number of its descriptor VGPR in VK8. The
 * immediate forms encode a channel index and do not read that register. */
static inline int
lco_sio_descriptor_vgpr(const struct lco_instr *instr)
{
   if (instr->opcode == LCO_OPCODE_SIOWRROT && instr->num_srcs == 5 &&
       instr->srcs[4].kind == LCO_INDEX_CONSTANT && instr->srcs[4].value <= UINT8_MAX)
      return instr->srcs[4].value;
   return -1;
}

/* The IR carries VK8 as a literal field for the packer. Analyses that ask
 * what the instruction reads must see the register named by that field. */
static inline struct lco_index
lco_instr_read_operand(const struct lco_instr *instr, unsigned source)
{
   if (source == 4 && lco_sio_descriptor_vgpr(instr) >= 0)
      return lco_fixed(LCO_REG_VGPR, instr->srcs[source].value);
   return instr->srcs[source];
}

/* VOP2_CARRY_IN encodes the carry/borrow source and destination in RD8.
 * The operand is listed once in the pack signature but also writes its
 * assigned SGPR or predicate. */
static inline bool
lco_instr_writes_carry(const struct lco_instr *instr)
{
   return lco_opcode_infos[instr->opcode].format == LCO_FORMAT_VOP2_CARRY_IN &&
          instr->num_srcs == 3;
}

static inline unsigned
lco_instr_write_count(const struct lco_instr *instr)
{
   return instr->num_defs + lco_instr_writes_carry(instr);
}

static inline struct lco_index
lco_instr_write_operand(const struct lco_instr *instr, unsigned d)
{
   return d < instr->num_defs ? instr->defs[d] : instr->srcs[2];
}

bool lco_registers_conflict(const struct lco_instr *a, const struct lco_instr *b);

/* True when the instruction is per-lane at run time, i.e. when the hardware has
 * to gate it.  Vector instructions are; so are the value-copy pseudos whose
 * destinations are VGPRs, because lco_ssa_elimination lowers them to v_mov
 * after allocation and the move inherits the selector recorded here.  A copy of
 * scalar data or a mask is wave-wide and stays ungated. */
static inline bool
lco_instr_accepts_gate(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if ((unsigned)info->machine_opcode < LG200_OPCODE_COUNT &&
       lg200_opcode_infos[info->machine_opcode].has_pj2)
      return true;
   /* The TP4 prefix rotates the source quad. Its following instruction writes
    * only lanes selected by the gate on this pseudo. */
   if (instr->opcode == LCO_OPCODE_P_QUAD_PERM || instr->opcode == LCO_OPCODE_P_QUAD_SUB ||
       instr->opcode == LCO_OPCODE_P_PHI_GATE)
      return true;
   /* An address add writes two VGPRs and is per-lane like any other vector
    * instruction, so it carries the selector it runs under.  It has to: the
    * pair is expanded into v_add_u32 + v_addc_u32 after execution SSA is
    * sealed, and those two inherit this gate. */
   if (instr->opcode == LCO_OPCODE_P_ADDR_ADD)
      return true;
   /* Implicit uniform narrowing lowers to firstv2s, which reads the first
    * selected lane. Its uniformity proof must use that same predicate. */
   if (instr->opcode == LCO_OPCODE_P_COPY && instr->num_defs == 1 && instr->num_srcs == 1 &&
       instr->defs[0].reg_class == LCO_REG_SGPR && instr->srcs[0].reg_class == LCO_REG_VGPR)
      return true;
   if (!info->is_value_copy || instr->num_defs == 0)
      return false;
   for (unsigned d = 0; d < instr->num_defs; ++d)
      if (instr->defs[d].reg_class != LCO_REG_VGPR)
         return false;
   return true;
}

/* PJ2 selects an absolute lane mask. A zero selector reads p0. */
static inline int
lco_instr_physical_gate(const struct lco_instr *instr)
{
   const struct lco_opcode_info *info = &lco_opcode_infos[instr->opcode];
   if ((unsigned)info->machine_opcode >= LG200_OPCODE_COUNT ||
       !lg200_opcode_infos[info->machine_opcode].has_pj2 ||
       lco_gate_selector(instr) >= LCO_PREDICATE_COUNT)
      return -1;
   return lco_gate_selector(instr);
}

/* The original word for a gated phi update. The final wait pass orders
 * the load's writeback before a subsequent partial overwrite. */
static inline bool
lco_is_parent_word_load(const struct lco_instr *instr)
{
   return instr && instr->opcode == LCO_OPCODE_LOAD_V_BUFF_B32 && instr->num_defs == 1 &&
          instr->defs[0].kind == LCO_INDEX_TEMP && instr->defs[0].reg_class == LCO_REG_VGPR &&
          lco_gate_selector(instr) == 0;
}

/* A gated vector write preserves the excluded lanes. A
 * later consumer can therefore still depend on an earlier definition. Before
 * mask emission a vector copy inherits the installed mask and has no encoded
 * PJ2 yet. Its untouched lanes reach the merge through the previous value. */
static inline bool
lco_instr_may_write_partial(const struct lco_instr *instr, struct lco_index def)
{
   return def.reg_class == LCO_REG_VGPR &&
          (instr->gate.kind != LCO_INDEX_UNDEF ||
           lco_opcode_infos[instr->opcode].is_value_copy ||
           lco_instr_physical_gate(instr) >= 0);
}

static inline unsigned
lco_fixed_predicate_bit(struct lco_index reg)
{
   if (reg.kind != LCO_INDEX_FIXED ||
       (reg.reg_class != LCO_REG_LANE_MASK && reg.reg_class != LCO_REG_SGPR))
      return 0;
   if (reg.value < LCO_PREDICATE_BASE || reg.value >= LCO_PREDICATE_END)
      return 0;
   return 1u << (reg.value - LCO_PREDICATE_BASE);
}

static inline unsigned
lco_instr_predicate_reads(const struct lco_instr *instr)
{
   const unsigned gate = lco_gate_selector(instr);
   unsigned slots = lco_instr_accepts_gate(instr) && gate < LCO_PREDICATE_COUNT ? 1u << gate : 0;
   for (unsigned s = 0; s < instr->num_srcs; ++s)
      slots |= lco_fixed_predicate_bit(instr->srcs[s]);
   return slots;
}

/* Explicit definitions and the read/write carry operand. */
static inline unsigned
lco_instr_predicate_writes(const struct lco_instr *instr)
{
   unsigned slots = 0;
   for (unsigned d = 0; d < lco_instr_write_count(instr); ++d)
      slots |= lco_fixed_predicate_bit(lco_instr_write_operand(instr, d));
   return slots;
}

#endif
