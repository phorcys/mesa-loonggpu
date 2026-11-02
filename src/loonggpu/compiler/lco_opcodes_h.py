#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import sys

sys.dont_write_bytecode = True

from lco_opcodes import (FORMATS, MAX_DEF_GROUP_SIZE, MAX_DEFS, MAX_SRCS,
                         OPCODES)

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

enum lco_opcode {""" % (MAX_DEFS, MAX_SRCS, MAX_DEF_GROUP_SIZE))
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
   /* Relative latency/throughput class for the list scheduler (0 =
    * unknown); see lco_opcodes.py LATENCY_CLASS_NAMES. */
   uint8_t latency_class;
   uint8_t throughput_class;
   /* Relative latency in GPU ticks (0 = unknown); see lco_opcodes.py
    * MEASURED_LATENCY_TICKS.  The scheduler uses it only under
    * LCO_DAG_LATENCY_CLASS. */
   uint8_t latency_ticks;
   uint8_t def_types[LCO_MAX_DEFS];
   uint8_t src_types[LCO_MAX_SRCS];
   bool is_pseudo;
   bool can_pack;
   bool is_terminator;
   bool can_eliminate;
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
};

extern const struct lco_opcode_info lco_opcode_infos[LCO_OPCODE_COUNT];

/* Per-format lane-wise-ALU property (see LANE_ALU_FORMATS).  It lives beside
 * the formats rather than in a hand-written switch so adding a format cannot
 * silently change uniformity or scheduling behaviour. */
extern const bool lco_format_is_lane_alu_table[LCO_FORMAT_COUNT];

/* Fixed mode bits a format always carries, indexed by lco_format.  The packer
 * ORs them into the encoding before writing the operand fields, so a new
 * format's mode bits are table data rather than a bare hex constant at a
 * case. */
extern const uint32_t lco_format_fixed_lo[LCO_FORMAT_COUNT];
extern const uint32_t lco_format_fixed_hi[LCO_FORMAT_COUNT];

#endif
""")
