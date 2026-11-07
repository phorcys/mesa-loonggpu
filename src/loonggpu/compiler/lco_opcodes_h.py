#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import sys

sys.dont_write_bytecode = True

from lco_opcodes import (FORMATS, MAX_DEF_GROUP_SIZE, MAX_DEFS,
                         MAX_PARALLEL_COPY_WIDTH, MAX_SRCS, OPCODES)

print("""/* Generated file, do not edit. */
#ifndef LCO_OPCODES_H
#define LCO_OPCODES_H

#include "lg200_isa.h"

#include <stdbool.h>
#include <stdint.h>

enum lco_operand_type {
   LCO_OPERAND_SGPR = 1 << 0,
   LCO_OPERAND_VGPR = 1 << 1,
   LCO_OPERAND_LANE_MASK = 1 << 2,
   LCO_OPERAND_SCC = 1 << 3,
   LCO_OPERAND_CONSTANT = 1 << 4,
};

#define LCO_MAX_DEFS %d
#define LCO_MAX_SRCS %d
/* Widest definition group in the opcode model. */
#define LCO_MAX_DEF_GROUP_SIZE %d
/* Widest tuple a parallel-copy pseudo materializes (see
 * lco_p_parallelcopy_for_width).  Arrays that hold a tuple while it is being
 * built size themselves from this instead of a literal. */
#define LCO_MAX_PARALLEL_COPY_WIDTH %d

enum lco_opcode {""" % (MAX_DEFS, MAX_SRCS, MAX_DEF_GROUP_SIZE,
                          MAX_PARALLEL_COPY_WIDTH))
for opcode in OPCODES:
    print(f"   LCO_OPCODE_{opcode.enum_name},")
print("   LCO_OPCODE_COUNT,\n};\n")

print("enum lco_format {")
for format in FORMATS:
    print(f"   LCO_FORMAT_{format.upper()},")
# The count sentinel sizes the table-driven dispatch in lco_pack.c.
print("   LCO_FORMAT_COUNT,")
print("};\n")

print("""enum lco_lane_mask_clobber {
   LCO_LANE_MASK_CLOBBER_NONE,
   LCO_LANE_MASK_CLOBBER_BUFFER,
   LCO_LANE_MASK_CLOBBER_SAMPLER,
   LCO_LANE_MASK_CLOBBER_FLAT,
   /* No measurement covers this class, so the entry stays conservative. */
   LCO_LANE_MASK_CLOBBER_ATOMIC,
};

enum lco_wait_class {
   LCO_WAIT_NONE,
   LCO_WAIT_VECTOR_MEMORY,
   LCO_WAIT_SCALAR_MEMORY,
   LCO_WAIT_SIO_EMIT,
};

/* Memory effects.  Read and write are independent: an atomic does both.
 * Scope and memory ordering are not modelled per instruction: every access
 * the selector emits is device scope and relaxed. */
enum lco_mem_kind {
   LCO_MEM_NONE = 0,
   LCO_MEM_READ = 1,
   LCO_MEM_WRITE = 2,
   LCO_MEM_READ_WRITE = 3,
};

/* Which memory the effect lands in.  Two accesses to the same value need an
 * unchanged generation of *this* space: a shared-memory store cannot change
 * what a buffer load read.  Generic (flat) accesses are GLOBAL, and because
 * flat addressing may reach the shared aperture, a GLOBAL write also advances
 * LDS.  The reverse direction does not hold. */
enum lco_mem_space {
   LCO_MEM_SPACE_NONE = 0,
   LCO_MEM_SPACE_GLOBAL = 1,
   LCO_MEM_SPACE_LDS = 2,
   LCO_MEM_SPACE_TEXTURE = 3,
   LCO_MEM_SPACE_COUNT = 4,
};

enum lco_stream_effect {
   LCO_STREAM_NONE,
   LCO_STREAM_SYNC,
   LCO_STREAM_ISSUE,
   LCO_STREAM_INTERPOLATION,
   LCO_STREAM_STAGE_IO,
};

enum lco_schedule_cost_kind {
   LCO_SCHEDULE_COST_UNKNOWN,
   LCO_SCHEDULE_COST_CHAIN,
   LCO_SCHEDULE_COST_WINDOW,
};

struct lco_opcode_info {
   const char *name;
   uint8_t num_defs;
   uint8_t num_srcs;
   uint8_t def_group_size;
   uint8_t def_group_alignment;
   uint8_t src_group_size;
   uint8_t src_group_alignment;
   int8_t two_address_src;
   uint8_t lane_mask_clobber;
   uint8_t wait_class;
   /* Slopes of the compute timestamp windows. Zero means unavailable. */
   enum lco_schedule_cost_kind cost_kind : 8;
   uint8_t latency_ticks;
   uint8_t issue_ticks;
   uint8_t def_types[LCO_MAX_DEFS];
   uint8_t src_types[LCO_MAX_SRCS];
   bool is_pseudo;
   bool can_pack;
   bool is_terminator;
   bool can_eliminate;
   uint8_t stream_effect;
   bool scc_clobber;
   /* Copy semantics: the definition takes the source value unchanged, so the
    * uniformity analysis can propagate a uniform source.  Generated from
    * OPCODES so a new copy pseudo cannot silently miss the property. */
   bool is_value_copy;
   /* Group copy (p_parallelcopy2..10): the definition is a materialized
    * tuple whose sources may be defined later, which register allocation and
    * the validator treat specially.  p_copy and the scalar copies are not
    * group copies. */
   bool is_parallel_copy;
   /* Every parallel-copy form the SSA-destruction pass lowers, scalar SGPR
    * copies included (unlike is_parallel_copy). */
   bool is_ssa_parallel_copy;
   /* The operands may be exchanged without changing the result (add, mul,
    * and, or, xor, min, max).  Value numbering canonicalises the operand
    * order with it, so a + b and b + a are one expression. */
   bool is_commutative;
   /* This is a phi.  Its sources belong to different CFG edges, so it must
    * be lowered to edge copies before anything reads the operands as ordinary
    * sources. */
   bool is_phi;
   /* What this opcode does to memory.  Derived from the format in
    * lco_opcodes.py and validated there, so the wait and hazard passes can ask
    * the opcode instead of re-deriving it from the format. */
   enum lco_mem_kind mem_kind;
   /* The space that effect lands in.  Also derived and validated in
    * lco_opcodes.py. */
   enum lco_mem_space mem_space;
   /* A flat write may reach the shared aperture, so it advances LDS too,
    * while a buffer or descriptor write cannot. */
   bool aliases_shared;
   enum lco_format format;
   enum lg200_opcode machine_opcode;
   /* This opcode carries a 64-bit value in a VGPR pair (the vop*_wide
    * families).  Register allocation asks this to tie the two halves of one
    * value into a single live range instead of keeping its own format list:
    * the hand-written list in lco_ra_place.c had drifted to four of the six
    * families, so the second register of a 64-bit compare or conversion never
    * received a range (RA-006).  Derived in lco_opcodes.py. */
   bool has_wide_value;
   /* Consecutive-register pair windows this opcode's format carries (one for
    * the vop1_wide family and vop2_wide_mixed, two for vop2_wide and
    * vop2_wide_compare, three for vop3_wide).  The allocator registers that
    * many pairs so the two halves of a 64-bit value stay in one consecutive,
    * evenly based register pair.  The count is the format's (WIDE_PAIR_COUNTS
    * in lco_opcodes.py), so the allocator does not keep a hand-written copy
    * that can fall behind the ISA (RA-006). */
   uint8_t wide_pair_count;
   /* Bit w set when a w-register source tuple is encodable for this opcode's
    * format: the sampler families fix their register window in the encoding
    * (samp 3-5 plus the eight-slot shadow-gradient carrier, samp_d 4-10,
    * samp_l 3-5), and every format not listed takes any consecutive run.
    * Zero means no window.  The packer reads this instead of repeating the
    * range in each case; the window itself lives once, in SRC_TUPLE_WINDOWS
    * in lco_opcodes.py (ENC-009). */
   uint16_t src_tuple_sizes;
};

extern const struct lco_opcode_info lco_opcode_infos[LCO_OPCODE_COUNT];

/* MODIFIER_FORMATS describes the encodable abs/neg fields. The builder
 * and operand validator both consult this table. */
extern const bool lco_format_has_modifiers[LCO_FORMAT_COUNT];

/* Per-format lane-wise-ALU property (see LANE_ALU_FORMATS).  It lives beside
 * the formats rather than in a hand-written switch so adding a format cannot
 * silently change uniformity or scheduling behaviour. */
extern const bool lco_format_is_lane_alu_table[LCO_FORMAT_COUNT];

/* Legacy non-operand bits reviewed for this exact machine row and packer. */
extern const struct lg200_instruction lco_pack_overrides[LCO_OPCODE_COUNT];

/* The parallel-copy pseudo that materializes a tuple of `width` consecutive
 * registers, or LCO_OPCODE_COUNT when the model has no copy of that width
 * (2-5, 8, 9 and 10 exist).  Generated from the pseudos' own definition
 * groups, so a selector that materializes a tuple asks the model for the
 * width instead of spelling p_parallelcopy3/4/8/9/10 out in a ladder
 * (TEXGS-003). */
enum lco_opcode lco_p_parallelcopy_for_width(unsigned width);

#endif
""")
