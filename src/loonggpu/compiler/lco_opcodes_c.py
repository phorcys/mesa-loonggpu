#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import sys

sys.dont_write_bytecode = True

from lco_pack_overrides import read_overrides
from lco_opcodes import (FORMATS, LANE_ALU_FORMATS,
                         LANE_MASK_CLOBBER_NAMES, MAX_DEFS, MAX_SRCS,
                         MODIFIER_FORMATS, OPCODES, PARALLEL_COPY_FOR_WIDTH,
                         WAIT_CLASS_NAMES, enum_name)


def masks(values, size):
    return "{" + ", ".join([*(f"0x{value:02x}" for value in values),
                              *("0" for _ in range(size - len(values)))]) + "}"

print("""/* Generated file, do not edit. */
#include "lco_opcodes.h"

const struct lco_opcode_info lco_opcode_infos[LCO_OPCODE_COUNT] = {""")
for opcode in OPCODES:
    can_pack = opcode.machine is not None
    machine = (f"LG200_OPCODE_{enum_name(opcode.machine)}"
               if opcode.machine is not None else "LG200_OPCODE_INVALID")
    print(f'   [LCO_OPCODE_{opcode.enum_name}] = {{"{opcode.name}", '
          f'{len(opcode.defs)}, {len(opcode.srcs)}, '
          f'{opcode.def_group_size}, {opcode.def_group_alignment}, '
          f'{opcode.src_group_size}, {opcode.src_group_alignment}, '
          f'{opcode.two_address_src}, '
          f'LCO_LANE_MASK_CLOBBER_'
          f'{LANE_MASK_CLOBBER_NAMES[opcode.lane_mask_clobber]}, '
          f'LCO_WAIT_{WAIT_CLASS_NAMES[opcode.wait_class]}, '
          f'LCO_SCHEDULE_COST_{opcode.cost_kind}, '
          f'{opcode.latency_ticks}, {opcode.issue_ticks}, '
          f'{masks(opcode.defs, MAX_DEFS)}, {masks(opcode.srcs, MAX_SRCS)}, '
          f'{str(opcode.pseudo).lower()}, {str(can_pack).lower()}, '
          f'{str(opcode.terminator).lower()}, '
          f'{str(opcode.can_eliminate).lower()}, '
          f'LCO_STREAM_{opcode.stream_effect}, '
          f'{str(opcode.scc_clobber).lower()}, '
          f'{str(opcode.is_value_copy).lower()}, '
          f'{str(opcode.is_parallel_copy).lower()}, '
          f'{str(opcode.is_ssa_parallel_copy).lower()}, '
          f'{str(getattr(opcode, "commutative", False)).lower()}, '
          f'{str(getattr(opcode, "is_phi", False)).lower()}, '
          f'LCO_MEM_{opcode.mem_kind_name}, '
          f'LCO_MEM_SPACE_{opcode.mem_space_name}, '
          f'{str(opcode.aliases_shared).lower()}, '
          f'LCO_FORMAT_{opcode.format.upper() if opcode.format else "FIXED"}, '
          f'{machine}, '
          f'{str(opcode.has_wide_value).lower()}, '
          f'{opcode.wide_pair_count}, '
          f'{opcode.src_tuple_sizes}}},')
print("};")

print("""
/* MODIFIER_FORMATS describes the encodable abs/neg fields. The builder
 * and operand validator both consult this table. */
const bool lco_format_has_modifiers[LCO_FORMAT_COUNT] = {""")
for format in FORMATS:
    print(f'   [LCO_FORMAT_{format.upper()}] = '
          f'{str(format in MODIFIER_FORMATS).lower()},')
print("};\n")

print("""
const bool lco_format_is_lane_alu_table[LCO_FORMAT_COUNT] = {""")
for format in FORMATS:
    print(f'   [LCO_FORMAT_{format.upper()}] = '
          f'{str(format in LANE_ALU_FORMATS).lower()},')
print("};")

print("""
enum lco_opcode
lco_p_parallelcopy_for_width(unsigned width)
{
   switch (width) {""")
for width in sorted(PARALLEL_COPY_FOR_WIDTH):
    print(f'   case {width}: return LCO_OPCODE_'
          f'{PARALLEL_COPY_FOR_WIDTH[width].enum_name};')
print("""   default: return LCO_OPCODE_COUNT;
   }
}
""")

overrides = read_overrides(OPCODES)
print("const struct lg200_instruction lco_pack_overrides[LCO_OPCODE_COUNT] = {")
for opcode in OPCODES:
    key = opcode.machine, opcode.format
    if key in overrides:
        lo, hi = overrides[key]
        print(f"   [LCO_OPCODE_{opcode.enum_name}] = {{0x{lo:08x}, 0x{hi:08x}}},")
print("};")
