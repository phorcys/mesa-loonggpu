# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import csv
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True


SGPR = 1 << 0
VGPR = 1 << 1
LANE_MASK = 1 << 2
SCC = 1 << 3
CONSTANT = 1 << 4

ANY_REG = SGPR | VGPR | LANE_MASK | SCC
ANY_VALUE = ANY_REG | CONSTANT
VOP_SOURCE = ANY_REG
VOP_SOURCE_OR_CONSTANT = VOP_SOURCE | CONSTANT

# 323216 MMA writes 32 words and consumes a 32-word accumulator and two
# four-word packed sources.
MAX_DEFS = 40
MAX_SRCS = 40

FORMATS = (
    "fixed",
    "check",
    "sop1",
    "sop2",
    "sop3",
    "sop_imm_b32",
    "sop_imm_binary",
    "sop_imm_compare",
    "sop2_two_address",
    "vop0",
    "vop1",
    "vop1_sgpr_dst",
    "vop2",
    "vop2_dp4a",
    "vop2_carry",
    "vop2_carry_in",
    "vop2_compare",
    "vop3",
    "vop3_select",
    "vop_imm_b32",
    "vop_imm_binary",
    "vop_imm_compare",
    "vop2_two_address",
    "vop_imm_two_address",
    "vop1_wide_dst",
    "vop1_wide_src",
    "vop1_wide",
    "vop2_wide",
    "vop2_wide_compare",
    "vop2_wide_mixed",
    "vop3_wide",
    "mma_8816",
    "mma_323216",
    "prefix_tp4",
    "branch_x32",
    "branch_x40",
    "load_s_flat_w4",
    "load_s_flat_w8",
    "load_s_buff",
    "load_v_buff",
    "load_v_buff_subword",
    "load_v_buff_fmtdesc",
    "atomic_v_buff",
    "atomic_v_buff_cmpswap",
    "atomic_v_buff_wide",
    "atomic_v_buff_cmpswap_wide",
    "load_v_flat",
    "atomic_v_flat",
    "atomic_v_flat_cmpswap",
    "atomic_v_flat_wide",
    "atomic_v_flat_cmpswap_wide",
    "store_v_flat",
    "store_v_buff",
    "store_v_buff_bl",
    "store_v_buff_subword",
    "load_sm_interp",
    "sm_perm",
    "sm_mem",
    "sm_atomic",
    "sm_atomic_cmpswap",
    "v_interp_1_f32",
    "v_interp_2_f32",
    "v_interp_mov_b32",
    "samp",
    "samp_b",
    "samp_c",
    "samp_d",
    "samp_l",
    "gather",
    "load_v_tex_mip",
    "siowrrot_imm",
    "siowrrot_imm_c4",
    "sioexport",
    "siordrot_id_c4",
    "siowrrot",
    "v_emit2",
    "v_emit3",
)


# Memory effects.  The effect belongs to the instruction set, not to the
# instruction: a load reads, a store writes, an atomic does both.  Putting it in
# the opcode model means the wait and hazard passes do not re-derive it from the
# format switch, and a new memory opcode cannot be added without a decision.
_MEM_READ_FORMATS = {
    "load_s_flat_w4", "load_s_flat_w8", "load_s_buff", "load_v_buff",
    "load_v_buff_subword", "load_v_buff_fmtdesc", "load_v_flat",
    "load_v_tex_mip", "gather", "samp", "samp_b", "samp_c", "samp_d",
    "samp_l",
    # Shared-memory reads: the interpolator fetch and the permute both read
    # the LDS rows the wait pass tracks.
    "load_sm_interp", "sm_perm",
}
_MEM_WRITE_FORMATS = {
    "store_v_flat", "store_v_buff", "store_v_buff_bl", "store_v_buff_subword",
}
_MEM_READ_WRITE_FORMATS = {
    "atomic_v_buff", "atomic_v_buff_cmpswap", "atomic_v_buff_wide",
    "atomic_v_buff_cmpswap_wide", "atomic_v_flat", "atomic_v_flat_cmpswap",
    "atomic_v_flat_wide", "atomic_v_flat_cmpswap_wide", "sm_atomic",
    "sm_atomic_cmpswap", "sm_mem",
}


# Lane-wise ALU formats: the result is a per-lane function of its lane-wise
# sources, so a uniform source keeps the result uniform.  vop0
# (v_threadid_u32) is deliberately absent: it is per-lane but not a function
# of its sources, so the uniformity analysis must treat it as a per-lane
# producer.  Memory, check, branch, sampler and interpolation formats are
# absent for the same reason.
LANE_ALU_FORMATS = frozenset((
    "vop1",
    "vop1_sgpr_dst",
    "vop2",
    "vop2_dp4a",
    "vop2_carry",
    "vop2_carry_in",
    "vop2_compare",
    "vop3",
    "vop3_select",
    "vop_imm_b32",
    "vop_imm_binary",
    "vop_imm_compare",
    "vop2_two_address",
    "vop_imm_two_address",
    "vop1_wide_dst",
    "vop1_wide_src",
    "vop1_wide",
    "vop2_wide",
    "vop2_wide_compare",
    "vop2_wide_mixed",
    "vop3_wide",
))


def enum_name(name):
    value = re.sub(r"[^A-Z0-9]+", "_", name.upper()).strip("_")
    if not value or value[0].isdigit():
        raise ValueError(f"invalid opcode name: {name}")
    return value

# ---------------------------------------------------------------------------
# The operand signature of each packing format: one definition, in one place.
#
# A format is the ISA's statement about *shape*: which operand slots the
# encoding has, what may sit in each, and whether it can carry a source
# modifier.  That statement used to exist only as the sum of the 690 opcode
# declarations - the same (VGPR,) / (VOP_SOURCE_OR_CONSTANT,) pair written out
# again for every member of a family - so an opcode could declare an operand
# shape its format cannot encode and nothing noticed until the builder refused
# it at runtime (WP-08b had to add a fourth refusal state for that).
#
# Each entry is a tuple of legal operand shapes, a shape being
# (definition class per slot, source class per slot).  A format with one shape
# is the common case: the shape is the format, and a declaration may omit
# defs=/srcs= entirely.  A format with several shapes (the load/store families
# vary their register count by width, samp by dimension) lists them all, and a
# declaration still has to say which one it means - the validation below then
# holds it to a shape the encoding actually has.
#
# The shapes listed are the reviewed set: a table revision that changes or adds
# one is a shape the format does not have, so it raises here instead of
# reaching the packer as a runtime refusal.
class Repeat:
    """A run of operand slots the encoding lets vary in length (WP-25b).

    The width families spell their operand list out per mnemonic - load_v_buff
    declares one, two, three or four VGPR definitions depending on the
    b32/b64/b96/b128 suffix - so a signature made only of exact shapes would
    need one tuple per member and would not answer is-this-shape-legal.
    A Repeat names the run (mask) and the lengths the encoding accepts, which
    is the format fact; which length a given opcode uses stays in its
    declaration.

    Matching is a small backtracking walk, so a pattern can mix fixed slots
    with varied runs: gather is four VGPR definitions and three to seven VGPR
    sources followed by the s8 image and s4 sampler pair.
    """

    def __init__(self, mask, minimum, maximum):
        if minimum < 1 or maximum < minimum:
            raise ValueError("invalid repeat range")
        self.mask = mask
        self.minimum = minimum
        self.maximum = maximum

    def lengths(self, masks, index):
        """Run lengths this element may consume at index, longest first."""
        if index >= len(masks):
            return []
        for count in range(min(self.maximum, len(masks) - index),
                           self.minimum - 1, -1):
            if all(mask == self.mask for mask in masks[index:index + count]):
                yield count


def slots_match(pattern, masks, index=0, item=0):
    """Does masks match the slot pattern from index/item on?"""
    if item == len(pattern):
        return index == len(masks)
    element = pattern[item]
    if isinstance(element, Repeat):
        for count in element.lengths(masks, index):
            if slots_match(pattern, masks, index + count, item + 1):
                return True
        return False
    if index >= len(masks) or masks[index] != element:
        return False
    return slots_match(pattern, masks, index + 1, item + 1)


def shape_matches(shape, defs, srcs):
    """Is (defs, srcs) one of the shapes this pattern allows?"""
    return (slots_match(shape[0], tuple(defs)) and
            slots_match(shape[1], tuple(srcs)))


def describe_pattern(shape):
    """A signature pattern as text, for diagnostics."""
    def slot(element):
        if isinstance(element, Repeat):
            return "%s x %d..%d" % (describe_mask(element.mask),
                                     element.minimum, element.maximum)
        return describe_mask(element)

    return "(defs=(%s), srcs=(%s))" % (
        ", ".join(slot(e) for e in shape[0]),
        ", ".join(slot(e) for e in shape[1]))

FORMAT_SIGNATURES = {
    "atomic_v_buff": (
        ((VGPR,), (VGPR, SGPR, SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
    ),
    "atomic_v_buff_cmpswap": (
        ((VGPR, VGPR,), (VGPR, VGPR, SGPR, SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
    ),
    "atomic_v_buff_cmpswap_wide": (
        ((VGPR, VGPR, VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR, SGPR, SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
    ),
    "atomic_v_buff_wide": (
        ((VGPR, VGPR,), (VGPR, VGPR, SGPR, SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
    ),
    "atomic_v_flat": (
        ((VGPR,), (VGPR, VGPR, VGPR, SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "atomic_v_flat_cmpswap": (
        ((VGPR,), (VGPR, VGPR, VGPR, VGPR, SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "atomic_v_flat_cmpswap_wide": (
        ((VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR, VGPR, VGPR, SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "atomic_v_flat_wide": (
        ((VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR, SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "branch_x32": (
        ((), (CONSTANT,)),
    ),
    "branch_x40": (
        ((), (SGPR | LANE_MASK | SCC, CONSTANT,)),
    ),
    "check": (
        ((), ()),
    ),
    "fixed": (
        ((), ()),
    ),
    "gather": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 2, 7), SGPR, SGPR,)),
    ),
    "load_s_buff": (
        ((SGPR,), (SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
        ((SGPR, SGPR, SGPR, SGPR,), (SGPR, SGPR, SGPR, SGPR, CONSTANT,)),
    ),
    "load_s_flat_w4": (
        ((SGPR, SGPR, SGPR, SGPR,), (SGPR, SGPR, CONSTANT,)),
    ),
    "load_s_flat_w8": (
        ((SGPR, SGPR, SGPR, SGPR, SGPR, SGPR, SGPR, SGPR,), (SGPR, SGPR, CONSTANT,)),
    ),
    "load_sm_interp": (
        ((VGPR,), (SGPR, CONSTANT,)),
    ),
    "load_v_buff": (
        ((Repeat(VGPR, 1, 4),), (VGPR, SGPR, CONSTANT,)),
    ),
    "load_v_buff_fmtdesc": (
        ((Repeat(VGPR, 1, 4),), (VGPR, SGPR, CONSTANT,)),
    ),
    "load_v_buff_subword": (
        ((VGPR,), (SGPR, CONSTANT,)),
    ),
    # The trailing pair is the wave-uniform base: a producer that does not use
    # a base names the architectural zero selector, which is a constant, so the
    # slots take constants as well as a register pair (addressing.md, Flat).
    "load_v_flat": (
        ((Repeat(VGPR, 1, 4),),
         (VGPR, VGPR, SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "load_v_tex_mip": (
        ((VGPR, VGPR, VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR, SGPR,)),
    ),
    "prefix_tp4": (
        ((), (CONSTANT,)),
    ),
    "samp": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 3, 4), SGPR, SGPR,)),
    ),
    "samp_b": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 3, 5), SGPR, SGPR,)),
    ),
    "samp_c": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 3, 5), SGPR, SGPR,)),
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 8, 8), SGPR, SGPR,)),
    ),
    "samp_d": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 4, 10), SGPR, SGPR,)),
    ),
    "samp_l": (
        ((Repeat(VGPR, 4, 4),), (Repeat(VGPR, 3, 5), SGPR, SGPR,)),
    ),
    "sioexport": (
        ((), (CONSTANT, CONSTANT,)),
    ),
    "siordrot_id_c4": (
        ((VGPR, VGPR, VGPR, VGPR,), (VGPR, VGPR, CONSTANT, CONSTANT,)),
    ),
    "siowrrot": (
        ((), (VGPR, CONSTANT, CONSTANT, CONSTANT, CONSTANT,)),
    ),
    "siowrrot_imm": (
        ((), (VGPR, CONSTANT, CONSTANT, CONSTANT, CONSTANT,)),
    ),
    "siowrrot_imm_c4": (
        ((), (VGPR, VGPR, VGPR, VGPR, CONSTANT, CONSTANT, CONSTANT, CONSTANT,)),
    ),
    "sm_atomic": (
        ((VGPR, VGPR,), (VGPR, VGPR, VGPR,)),
        ((VGPR,), (VGPR, VGPR,)),
    ),
    "sm_atomic_cmpswap": (
        ((VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR, VGPR,)),
        ((VGPR,), (VGPR, VGPR, VGPR,)),
    ),
    "sm_mem": (
        ((), (VGPR, VGPR, VGPR,)),
        ((), (VGPR, VGPR,)),
        ((VGPR,), (VGPR,)),
        ((VGPR, VGPR,), (VGPR,)),
    ),
    "sm_perm": (
        ((VGPR,), (VGPR, VGPR,)),
    ),
    "sop1": (
        ((SGPR,), (SGPR,)),
        ((SGPR,), (SGPR | LANE_MASK,)),
        ((LANE_MASK,), (SGPR | LANE_MASK,)),
        ((SGPR | LANE_MASK,), (SGPR | LANE_MASK | CONSTANT,)),
    ),
    "sop2": (
        ((SGPR,), (SGPR | CONSTANT, SGPR | CONSTANT,)),
        ((SGPR | LANE_MASK,), (SGPR | LANE_MASK | CONSTANT, SGPR | LANE_MASK | CONSTANT,)),
        ((SGPR | SCC,), (SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "sop2_two_address": (
        ((SGPR,), (SGPR | CONSTANT, SGPR,)),
    ),
    "sop3": (
        ((SGPR,), (SGPR | CONSTANT, SGPR | CONSTANT, SGPR | CONSTANT,)),
        ((SGPR,), (SGPR | CONSTANT, SGPR | CONSTANT, SGPR | SCC | CONSTANT,)),
    ),
    "sop_imm_b32": (
        ((SGPR | LANE_MASK,), (CONSTANT,)),
    ),
    "sop_imm_binary": (
        ((SGPR,), (SGPR, CONSTANT,)),
    ),
    "sop_imm_compare": (
        ((SCC,), (SGPR, CONSTANT,)),
    ),
    "store_v_buff": (
        ((), (VGPR, Repeat(VGPR, 1, 4), SGPR, CONSTANT,)),
    ),
    "store_v_buff_bl": (
        ((), (VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, CONSTANT,)),
    ),
    "store_v_buff_subword": (
        ((), (VGPR, VGPR, SGPR, CONSTANT,)),
    ),
    "store_v_flat": (
        ((), (Repeat(VGPR, 3, 6), SGPR | CONSTANT, SGPR | CONSTANT,)),
    ),
    "v_emit2": (
        ((), (VGPR, SGPR, VGPR | CONSTANT,)),
    ),
    "v_emit3": (
        ((), (VGPR, SGPR, VGPR | CONSTANT,)),
    ),
    "v_interp_1_f32": (
        ((VGPR,), (VGPR, VGPR,)),
    ),
    "v_interp_2_f32": (
        ((), (VGPR, VGPR, VGPR,)),
    ),
    "v_interp_mov_b32": (
        ((), (VGPR, SGPR, VGPR,)),
    ),
    "vop0": (
        ((VGPR,), ()),
    ),
    "vop1": (
        ((VGPR,), (ANY_VALUE,)),
    ),
    "vop1_sgpr_dst": (
        ((SGPR,), (VGPR,)),
    ),
    "vop1_wide": (
        ((VGPR, VGPR,), (ANY_VALUE, ANY_VALUE,)),
    ),
    "vop1_wide_dst": (
        ((VGPR, VGPR,), (ANY_VALUE,)),
    ),
    "vop1_wide_src": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_dp4a": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE, SGPR,)),
    ),
    "vop2_carry": (
        ((VGPR, SGPR | LANE_MASK,), (ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_carry_in": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE, SGPR | LANE_MASK,)),
    ),
    "vop2_compare": (
        ((SGPR | LANE_MASK,), (ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_two_address": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_wide": (
        ((VGPR, VGPR,), (ANY_VALUE, ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_wide_compare": (
        ((LANE_MASK,), (ANY_VALUE, ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop2_wide_mixed": (
        ((VGPR, VGPR,), (ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop3": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop3_select": (
        ((VGPR,), (ANY_VALUE, ANY_VALUE, LANE_MASK,)),
    ),
    "mma_8816": (
        ((VGPR, VGPR,), (VGPR, VGPR, VGPR, VGPR,)),
    ),
    "mma_323216": (
        ((VGPR,) * 32, (VGPR,) * 40),
    ),
    "vop3_wide": (
        ((VGPR, VGPR,), (ANY_VALUE, ANY_VALUE, ANY_VALUE, ANY_VALUE, ANY_VALUE, ANY_VALUE,)),
    ),
    "vop_imm_b32": (
        ((VGPR,), (CONSTANT,)),
    ),
    "vop_imm_binary": (
        ((VGPR,), (VGPR, CONSTANT,)),
    ),
    "vop_imm_compare": (
        ((LANE_MASK,), (VGPR, CONSTANT,)),
    ),
    "vop_imm_two_address": (
        ((VGPR,), (VGPR, CONSTANT, ANY_VALUE,)),
    ),
}

# Which formats can carry a source modifier (abs/neg).  The formats with a
# modifier field are the vector ALU ones; everything else has no bits for it,
# which is what lco_index_modifiers_valid() in lco_ir.c spells out as a switch
# today.  Generated into lco_format_modifiers[] so the switch can become a
# table lookup in one line when its owner takes it.
MODIFIER_FORMATS = frozenset({
    "vop1", "vop2", "vop2_carry", "vop2_carry_in", "vop2_compare", "vop3",
    "vop3_select",
})


# Signature disagreements collected while the table is built (see Opcode).
SIGNATURE_MISMATCHES = []


# Operand classes as the model names them, for diagnostics a person can read
# (the signature table is a wall of integers otherwise).
_CLASS_NAMES = ((SGPR, "SGPR"), (VGPR, "VGPR"), (LANE_MASK, "LANE_MASK"),
                (SCC, "SCC"), (CONSTANT, "CONSTANT"),
                (VOP_SOURCE, "VOP_SOURCE"),
                (VOP_SOURCE_OR_CONSTANT, "VOP_SOURCE_OR_CONSTANT"),
                (ANY_REG, "ANY_REG"), (ANY_VALUE, "ANY_VALUE"))


def describe_mask(mask):
    """One operand class mask as text."""
    for value, name in _CLASS_NAMES:
        if mask == value:
            return name
    parts = [name for value, name in _CLASS_NAMES[:5] if mask & value]
    return "|".join(parts) if parts else "%#x" % mask


def describe_shape(defs, srcs):
    """One operand shape as text: which class each slot accepts."""
    return "(defs=(%s), srcs=(%s))" % (
        ", ".join(describe_mask(d) for d in defs),
        ", ".join(describe_mask(s) for s in srcs))


class Opcode:
    def __init__(self, name, defs, srcs, machine=None, format=None, pseudo=False,
                 terminator=False, can_eliminate=False, def_group_size=0,
                 def_group_alignment=0, two_address_src=-1,
                 src_group_size=0, src_group_alignment=0,
                 is_value_copy=False, is_parallel_copy=False,
                 commutative=False, is_phi=False,
                 scc_clobber=False):
        if machine is not None and pseudo:
            raise ValueError(f"pseudo opcode {name} cannot map to a machine opcode")
        if machine is None and not pseudo:
            raise ValueError(f"machine opcode {name} requires a packing contract")
        if machine is not None and (not isinstance(machine, str) or not machine):
            raise ValueError(f"invalid machine opcode name for {name}")
        if format is not None and format not in FORMATS:
            raise ValueError(f"invalid format {format} for {name}")
        if machine is not None and (defs or srcs) and format is None:
            raise ValueError(f"fixed machine opcode {name} cannot ignore operands")
        if format is not None and machine is None:
            raise ValueError(f"format {format} for {name} requires a machine opcode")

        # The format owns the operand shape (WP-25).  A format with one shape
        # lets the declaration leave defs/srcs out; either way the shape the
        # opcode ends up with has to be one the encoding has, so a typo or a
        # copy-pasted family member is caught here instead of at pack time,
        # where the only available answer was a runtime refusal (WP-08b).
        effective_format = format or ("fixed" if machine is not None else None)
        shapes = (FORMAT_SIGNATURES.get(effective_format)
                  if machine is not None else None)
        if shapes is not None:
            # A format whose signature is one fixed shape lets the declaration
            # leave the operands out entirely.  A pattern with a Repeat cannot:
            # the length is the opcode's own business (b32 vs b128), so the
            # declaration still has to say which length it means.
            exact = (len(shapes) == 1 and
                     all(not isinstance(element, Repeat)
                         for side in shapes[0] for element in side))
            if exact:
                if not defs:
                    defs = shapes[0][0]
                if not srcs:
                    srcs = shapes[0][1]
            if not any(shape_matches(shape, defs, srcs) for shape in shapes):
                # Collected, not raised: this module is a *generation source*,
                # so a signature that lags a declaration must not break the
                # build for everyone else.  tests/test_opcodes.py asserts the
                # list is empty, which is where the disagreement is caught.
                SIGNATURE_MISMATCHES.append(
                    "%s declares %s, its %s format allows %s"
                    % (name, describe_shape(defs, srcs), effective_format,
                       "; ".join(describe_pattern(shape) for shape in shapes)))
        if terminator and can_eliminate:
            raise ValueError(f"terminator {name} cannot be eliminated")
        if two_address_src >= 0:
            tied_defs = def_group_size or 1
            if (pseudo or not defs or not srcs or
                    two_address_src + tied_defs > len(srcs)):
                raise ValueError(f"invalid two-address source for {name}")
            if tied_defs != len(defs):
                raise ValueError(f"two-address source must cover every def for {name}")
            for i in range(tied_defs):
                if (defs[i] not in (SGPR, VGPR) or
                        not (srcs[two_address_src + i] & defs[i])):
                    raise ValueError(
                        f"two-address source class must match def for {name}")
        self.name = name
        self.defs = tuple(defs)
        self.srcs = tuple(srcs)
        if len(self.defs) > MAX_DEFS or len(self.srcs) > MAX_SRCS:
            raise ValueError(f"too many operands for {name}")
        if any(mask <= 0 or mask > ANY_VALUE for mask in self.defs + self.srcs):
            raise ValueError(f"invalid operand mask for {name}")
        if any(mask & CONSTANT for mask in self.defs):
            raise ValueError(f"constant definition for {name}")
        # A group covers the *first* def_group_size definitions and they must
        # share one register file.  Trailing definitions are separate words the
        # instruction also writes - an address add writes its carry word next
        # to the aligned pair it forms - and the allocator already reads the
        # group as "defs[0..size)" (lco_ra_place.c place_group).
        if def_group_size and (
                def_group_size > len(self.defs) or def_group_size < 2 or
                len(set(self.defs[:def_group_size])) != 1 or
                self.defs[0] not in (SGPR, VGPR)):
            raise ValueError(f"invalid definition group for {name}")
        if def_group_alignment and (
                not def_group_size or
                (def_group_alignment & (def_group_alignment - 1)) != 0):
            raise ValueError(f"invalid definition group alignment for {name}")
        if src_group_size and (
                src_group_size > len(srcs) or src_group_size < 2 or
                len(set(srcs[:src_group_size])) != 1 or
                srcs[0] not in (SGPR, VGPR)):
            raise ValueError(f"invalid source group for {name}")
        if src_group_alignment and (
                not src_group_size or
                (src_group_alignment & (src_group_alignment - 1)) != 0):
            raise ValueError(f"invalid source group alignment for {name}")
        self.machine = machine
        self.format = format or ("fixed" if machine is not None else None)
        # Filled by the post-pass below; 0 means "unknown".
        self.pseudo = pseudo
        self.terminator = terminator
        self.can_eliminate = can_eliminate
        self.is_value_copy = is_value_copy
        self.commutative = commutative
        self.is_phi = is_phi
        self.mem_kind = 0
        self.mem_kind_name = "NONE"
        self.is_parallel_copy = is_parallel_copy
        self.scc_clobber = scc_clobber
        self.def_group_size = def_group_size
        self.def_group_alignment = def_group_alignment
        self.two_address_src = two_address_src
        self.src_group_size = src_group_size
        self.src_group_alignment = src_group_alignment

    @property
    def enum_name(self):
        return enum_name(self.name)


OPCODES = []
_OPCODE_NAMES = set()
_OPCODE_ENUMS = set()


def op(name, defs=(), srcs=(), machine=None, format=None, pseudo=False,
       terminator=False, can_eliminate=False, def_group_size=0,
       def_group_alignment=0, two_address_src=-1, src_group_size=0,
       src_group_alignment=0, is_value_copy=False, is_parallel_copy=False,
       is_phi=False, scc_clobber=False):
    opcode = Opcode(name, defs, srcs, machine, format, pseudo, terminator,
                    can_eliminate, def_group_size, def_group_alignment,
                    two_address_src, src_group_size, src_group_alignment,
                    is_value_copy, is_parallel_copy, is_phi=is_phi,
                    scc_clobber=scc_clobber)
    if opcode.name in _OPCODE_NAMES:
        raise ValueError(f"duplicate opcode name: {opcode.name}")
    if opcode.enum_name in _OPCODE_ENUMS:
        raise ValueError(f"duplicate opcode enum: {opcode.enum_name}")
    _OPCODE_NAMES.add(opcode.name)
    _OPCODE_ENUMS.add(opcode.enum_name)
    OPCODES.append(opcode)


def machine_op(name, **kwargs):
    op(name, machine=name, **kwargs)


# Compiler pseudos are part of LCO IR, not the LG200 machine ISA.
# The phi.  One definition, one source per predecessor in the block
# (the CFG order decides which edge a source belongs to).  It is not a
# value copy: RA reads each source at the predecessor exit. Physical
# lowering resolves the simultaneous writes. The source count follows the predecessor list,
# so the selector builds the instruction directly instead of through the
# generated builder, which insists on the declared count.
op("p_phi", defs=(ANY_REG,), srcs=(ANY_VALUE,) * 12, pseudo=True,
   is_phi=True)
op("p_phi_gate", defs=(), srcs=(), pseudo=True)
op("p_copy", defs=(ANY_REG,), srcs=(ANY_VALUE,), pseudo=True,
   can_eliminate=True, is_value_copy=True)
# A flat address is one aligned VGPR pair, but the two add words that form it
# are separate definitions, so a copy has to gather them afterwards.  This
# pseudo states the pair up front: the low and high results are an aligned run
# the allocator places as one, and the low add's carry word trails as its own
# definition.  Lowering expands it into v_add_u32 + v_addc_u32 once the
# registers are fixed, so the copy disappears.
op("p_addr_add", defs=(VGPR, VGPR, SGPR),
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 4,
   pseudo=True, def_group_size=2, def_group_alignment=2)
op("p_parallelcopy2", defs=(VGPR,) * 2,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 2,
   pseudo=True, can_eliminate=True, def_group_size=2,
   def_group_alignment=2, is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy3", defs=(VGPR,) * 3,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 3,
   pseudo=True, can_eliminate=True, def_group_size=3,
   def_group_alignment=2, is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy4", defs=(VGPR,) * 4,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 4,
   pseudo=True, can_eliminate=True, def_group_size=4,
   def_group_alignment=4, is_value_copy=True, is_parallel_copy=True)
# Five-slot materialization for the 2D array offset carriers: the plain
# explicit-LOD form is {offset, s, t, layer, lod} and the bias form is
# {offset, bias, s, t, layer}.  Both need the whole tuple consecutive so the
# sampler can consume it as one source group.
op("p_parallelcopy5", defs=(VGPR,) * 5,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 5,
   pseudo=True, can_eliminate=True, def_group_size=5,
   def_group_alignment=4, is_value_copy=True, is_parallel_copy=True)
# Six slots for a 2D gradient or a 1D array shadow gradient with offset.
op("p_parallelcopy6", defs=(VGPR,) * 6,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 6,
   pseudo=True, can_eliminate=True, def_group_size=6,
   is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy7", defs=(VGPR,) * 7,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 7,
   pseudo=True, can_eliminate=True, def_group_size=7,
   is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy8", defs=(VGPR,) * 8,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 8,
   pseudo=True, can_eliminate=True, def_group_size=8,
   def_group_alignment=8, is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy9", defs=(VGPR,) * 9,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 9,
   pseudo=True, can_eliminate=True, def_group_size=9,
   is_value_copy=True, is_parallel_copy=True)
# Ten-slot materialization for the widest texture carrier: the 3D
# gradient+offset tuple is {offset, ddx.xyz, ddy.xyz, coord.xyz}.  The ten defs
# are the packed carrier window and must stay consecutive; bases v0 and v2 both
# work, so no alignment beyond consecutiveness is required.
op("p_parallelcopy10", defs=(VGPR,) * 10,
   srcs=(VOP_SOURCE_OR_CONSTANT,) * 10,
   pseudo=True, can_eliminate=True, def_group_size=10,
   is_value_copy=True, is_parallel_copy=True)
op("p_parallelcopy40", defs=(VGPR,) * 40, srcs=(VOP_SOURCE_OR_CONSTANT,) * 40,
   pseudo=True, can_eliminate=True, def_group_size=40, def_group_alignment=4,
   is_value_copy=True, is_parallel_copy=True)
# The four-word scalar copy builds an aligned descriptor group out of registers
# that are not one: a uniform dynamic UBO read shifts the descriptor's base by a
# wave-uniform byte offset, and the shifted base no longer shares a group with
# the untouched stride/size words.  Sources are therefore registers as well as
# constants, exactly like the two-word form below.
op("p_parallelcopy_s4", defs=(SGPR,) * 4, srcs=(SGPR | CONSTANT,) * 4,
   pseudo=True, can_eliminate=True, def_group_size=4,
   def_group_alignment=4)
op("p_parallelcopy_s2", defs=(SGPR,) * 2,
   srcs=(SGPR | CONSTANT,) * 2,
   pseudo=True, can_eliminate=True, def_group_size=2,
   def_group_alignment=2)
op("p_quad_perm", defs=(VGPR,), srcs=(VGPR, CONSTANT), pseudo=True,
   can_eliminate=True)
op("p_quad_sub", defs=(VGPR,), srcs=(VGPR, VGPR, CONSTANT), pseudo=True,
   can_eliminate=True)

# Only instructions with an encoding contract belong here.
machine_op("check", format="check")
machine_op("exit", terminator=True)
machine_op("nop")
# Workgroup barrier.  Unlike check (a memory wait), this synchronizes the
# participating lanes of the current workgroup and orders workgroup-visible
# accesses across the barrier.  The LG200 encoding is entirely fixed - the XML
# parameter mask is zero on both halves - so no format fields are written and
# the base word from lg200.xml (inst_hi 0x402f0000, opcode field 0x2f) is the
# whole instruction, exactly like nop.  It takes no operands, so the generated
# builder takes no arguments.
machine_op("barrier")
# Control flow: b is an unconditional instruction-relative branch.  cb is taken
# when its condition is NON-zero and czb when it is ZERO; that is the polarity
# the emission in lco_select_nir.c relies on (when the then-arm is the
# fall-through, czb is issued against the else-arm so that a false condition
# enters the else-arm).  The signed instruction offset occupies LO[31:0];
# HI[7:0] holds the condition selector (an SGPR boolean, lane mask or SCC).
# Offsets are relative to the instruction after the branch and are backfilled
# during layout.
machine_op("b", srcs=(CONSTANT,), format="branch_x32", terminator=True)
# Conditional branches carry the condition register as their first source
# (an SGPR boolean, lane mask or SCC) and the instruction offset as the
# second.  cb jumps when the condition is non-zero, czb when it is zero
# (czb p0 BB_3 encodes 0x4034007c 0x12).
machine_op("cb", srcs=(SGPR | LANE_MASK | SCC, CONSTANT),
           format="branch_x40", terminator=True)
machine_op("czb", srcs=(SGPR | LANE_MASK | SCC, CONSTANT),
           format="branch_x40", terminator=True)
# The SOP1 operand field carries an inline constant: lco_pack_sop_selector()
# encodes CONSTANT through lco_vop_constant_selector, and lower emits
# s_mov_b32 with a constant source for a scalar copy.  The model has to say so
# or the validator rejects an instruction the packer accepts.
# The scalar-family condition-register table includes movement and selection
# among the implicit SCC writers. Their flag value is unresolved.
machine_op("s_mov_b32", defs=(SGPR | LANE_MASK,),
           srcs=(SGPR | LANE_MASK | CONSTANT,), format="sop1", can_eliminate=True, scc_clobber=True)
# Keep immediate moves outside a live SCC interval. Between a scalar
# compare and its select, this instruction can change the selected arm.
machine_op("s_mov_imm_b32",
           format="sop_imm_b32", can_eliminate=True, scc_clobber=True)
# s_wqm_b32 takes and returns any lane-mask register, not only a scalar one:
# "s_wqm_b32 p2, p1" expands p1's quads into p2 on both pipes.  The field is
# the same SOP1 general source.
machine_op("s_wqm_b32", defs=(LANE_MASK,), srcs=(SGPR | LANE_MASK,),
           format="sop1", can_eliminate=True, scc_clobber=True)
for name in ("s_clz_b32", "s_ctz_b32"):
    machine_op(name, defs=(SGPR,), srcs=(SGPR | LANE_MASK,), format="sop1",
               can_eliminate=True, scc_clobber=True)
for name in ("s_abs_i32", "s_bcnt_0_b32", "s_bcnt_1_b32", "s_bfrev_b32",
             "s_clb_b32", "s_clo_b32", "s_cto_b32",
             "s_ineg_i32", "s_not_b32", "s_sext_i32_i8",
             "s_sext_i32_i16", "s_quadmask_b32"):
    machine_op(name, defs=(SGPR,), srcs=(SGPR,), format="sop1",
               can_eliminate=True, scc_clobber=True)
for name in ("s_absdiff_i32", "s_absdiff_u32", "s_add_i32", "s_add_u32",
             "s_andn1_b32", "s_bfm_b32",
             "s_bitcmp0_b32", "s_bitcmp1_b32", "s_max_i32", "s_max_u32",
             "s_min_i32", "s_min_u32", "s_mul_hi_i32", "s_mul_hi_u32",
             "s_mul_i32", "s_mul_u32", "s_nand_b32", "s_nor_b32",
             "s_orn1_b32", "s_orn2_b32", "s_rotr_b32",
             "s_sll_b32", "s_sra_b32", "s_srl_b32", "s_sub_i32",
             "s_sub_u32", "s_xnor_b32"):
    # The bit tests write their scalar destination only.
    machine_op(name, defs=(SGPR,),
               srcs=(SGPR | CONSTANT, SGPR | CONSTANT), format="sop2",
               can_eliminate=True,
               scc_clobber=name not in ("s_bitcmp0_b32", "s_bitcmp1_b32"))
# Compare results use the same SOP selectors as s0-s3.  Preserve their
# non-uniform lane-mask class through boolean ALU.
for name in ("s_and_b32", "s_or_b32", "s_xor_b32"):
    machine_op(name, defs=(SGPR | LANE_MASK,),
               srcs=(SGPR | LANE_MASK | CONSTANT,) * 2, format="sop2",
               can_eliminate=True, scc_clobber=True)
# Fragment terminate follows the LG200 exec-mask sequence directly:
# p0 = p0 & ~kill_mask.  Ordinary scalar uses remain valid as well.
machine_op("s_andn2_b32", defs=(SGPR | LANE_MASK,),
           srcs=(SGPR | LANE_MASK | CONSTANT,) * 2, format="sop2",
           can_eliminate=True, scc_clobber=True)
for name in ("s_bfe_i32", "s_bfe_u32"):
    # Extract also sets SCC when the offset runs past the width; conservative
    # like the groups above (u-l-i-g documents the result, not the flag).
    machine_op(name, defs=(SGPR,),
               srcs=(SGPR | CONSTANT,) * 3, format="sop3",
               can_eliminate=True, scc_clobber=True)
# Two-address scalar bit operations: the bit index is the first source and
# the destination register is both the read-modify-write data operand and
# the result. Their carry result is tracked separately.
for name in ("s_bitset0_b32", "s_bitset1_b32"):
    machine_op(name, 
               format="sop2_two_address",
               two_address_src=1, can_eliminate=True, scc_clobber=True)
# Its encoded selector reads launch-owned index state (u-l-i-g s_movindex_b32.h).
machine_op("s_movindex_b32", defs=(SGPR,), srcs=(SGPR | CONSTANT,) * 3,
           format="sop3", scc_clobber=True)
for name in ("s_cmp_eq_i32", "s_cmp_eq_u32", "s_cmp_ge_i32",
             "s_cmp_ge_u32", "s_cmp_gt_i32", "s_cmp_gt_u32",
             "s_cmp_le_i32", "s_cmp_le_u32", "s_cmp_lt_i32",
             "s_cmp_lt_u32", "s_cmp_ne_i32", "s_cmp_ne_u32"):
    # The LG200 form writes the SCC directly (RD8 = 0x80, the scc,s,s
    # encoding); the SGPR-destination form exists but reads a stale SCC on the
    # fourth of four back-to-back compare chains, so the SCC form is the
    # compiler's only emitted one.
    machine_op(name, defs=(SGPR | SCC,),
               srcs=(SGPR | CONSTANT, SGPR | CONSTANT), format="sop2", can_eliminate=True)
for name in ("s_addc_u32", "s_subb_u32"):
    # Carry in, carry out: SCC is read as a source and written back.
    machine_op(name, defs=(SGPR,),
               srcs=(SGPR | CONSTANT, SGPR | CONSTANT,
                     SGPR | CONSTANT | SCC),
               format="sop3", can_eliminate=True, scc_clobber=True)
# The third source is the explicit condition selector: an SGPR boolean or the
# single SCC register at selector 0x80. The SCC form is the LG200 condition
# materializer and is consumed by uniform select and conversion.
machine_op("s_select_b32", defs=(SGPR,),
           srcs=(SGPR | CONSTANT, SGPR | CONSTANT, SGPR | CONSTANT | SCC),
           format="sop3", can_eliminate=True, scc_clobber=True)
for name in ("s_cmp_imm_eq_i32", "s_cmp_imm_eq_u32",
             "s_cmp_imm_ge_i32", "s_cmp_imm_ge_u32",
             "s_cmp_imm_gt_i32", "s_cmp_imm_gt_u32",
             "s_cmp_imm_le_i32", "s_cmp_imm_le_u32",
             "s_cmp_imm_lt_i32", "s_cmp_imm_lt_u32",
             "s_cmp_imm_ne_i32", "s_cmp_imm_ne_u32"):
    machine_op(name, 
               format="sop_imm_compare", can_eliminate=True)
for name in ("s_absdiff_imm_i32", "s_absdiff_imm_u32", "s_add_imm_i32",
             "s_add_imm_u32", "s_and_imm_b32", "s_andn1_imm_b32",
             "s_andn2_imm_b32", "s_max_imm_i32",
             "s_max_imm_u32", "s_min_imm_i32", "s_min_imm_u32",
             "s_mul_hi_imm_i32", "s_mul_hi_imm_u32", "s_mul_imm_i32",
             "s_mul_imm_u32", "s_nand_imm_b32", "s_nor_imm_b32",
             "s_or_imm_b32", "s_orn1_imm_b32", "s_orn2_imm_b32",
             "s_rotrrev_imm_b32", "s_sllrev_imm_b32",
             "s_srarev_imm_b32", "s_srlrev_imm_b32", "s_sub_imm_i32",
             "s_sub_imm_u32", "s_subrev_imm_i32", "s_subrev_imm_u32",
             "s_xnor_imm_b32", "s_xor_imm_b32"):
    machine_op(name, 
               format="sop_imm_binary", can_eliminate=True, scc_clobber=True)
for name in ("s_addc_imm_u32", "s_subb_imm_u32",
             "s_subbrev_imm_u32"):
    machine_op(name, 
               format="sop_imm_binary", can_eliminate=True, scc_clobber=True)
machine_op("prefix_tp4", srcs=(CONSTANT,), format="prefix_tp4")

# Core 32-bit ALU subset.  LCO materializes arbitrary constants with the
# immediate move; the instructions below accept inline selectors only where
# that contract holds.
machine_op("v_mov_b32", 
           format="vop1",
           can_eliminate=True)
machine_op("v_firstv2s_b32", 
           format="vop1_sgpr_dst", can_eliminate=True)
machine_op("v_threadid_u32", defs=(VGPR,), format="vop0",
           can_eliminate=True)
for name in ("v_bperm_sm_b32", "v_perm_sm_b32"):
    machine_op(name, format="sm_perm",
               can_eliminate=True)
# NIR subgroup shuffle only defines a result for a participating source
# invocation. Preserve that source-lane contract through physical placement.
op("subgroup_shuffle", machine="v_bperm_sm_b32", format="sm_perm", can_eliminate=True)
machine_op("v_mov_imm_b32", 
           format="vop_imm_b32", can_eliminate=True)

for name in ("v_abs_f32", "v_abs_i32", "v_bcnt0_u32", "v_bcnt1_u32",
             "v_bfrev_b32", "v_ceil_f32", "v_clb_u32", "v_clo_u32",
             "v_clz_u32", "v_cos_f32", "v_cto_u32", "v_ctz_u32",
             "v_exp2_f32", "v_floor_f32", "v_fract_f32", "v_ineg_i32",
             "v_log2_f32", "v_not_b32", "v_rcp_f32", "v_rndne_f32",
             "v_rsq_f32", "v_sin_f32", "v_sqrt_f32", "v_trunc_f32",
             "v_sext_i32_i8", "v_sext_i32_i16",
             "v_fcvt_f16_f32", "v_fcvt_f32_f16",
             "v_fcvt_f32_u80", "v_fcvt_f32_u82", "v_fcvt_f32_u83",
             "v_fcvt_i32flr_f32", "v_fcvt_i32rpi_f32",
             "v_fcvt_f32_i32", "v_fcvt_f32_u32", "v_fcvt_i32_f32",
             "v_fcvt_u32_f32", "v_frexp_exp_i32_f32",
             "v_frexp_mant_f32"):
    machine_op(name, format="vop1",
               can_eliminate=True)

for name in ("v_add_f32", "v_sub_f32", "v_mul_f32", "v_min_f32",
             "v_max_f32", "v_copysign_f32", "v_max_i32", "v_max_u32",
             "v_min_i32", "v_min_u32", "v_mul_i32", "v_mul_u32",
             "v_mul_hi_i32", "v_mul_hi_u32", "v_mul24_i32",
             "v_mul24_u32", "v_and_b32", "v_or_b32", "v_xor_b32",
             "v_bfm_b32", "v_ldexp_f32", "v_pack_f16rtz_f32",
             "v_pack_i16_i32", "v_pack_u16_u32", "v_rotr_b32",
             "v_mul24_hi_i32", "v_mul24_hi_u32", "v_mul_legacy_f32", "v_pack_snorm16_f32",
             "v_pack_unorm16_f32", "v_s2v_b32", "v_subrev_f32",
             "v_xnor_b32"):
    machine_op(name, 
               
               format="vop2",
               can_eliminate=True)

for name in ("v_sll_b32", "v_sra_b32", "v_srl_b32"):
    machine_op(name, 
               
               format="vop2", can_eliminate=True)

# Register-form absdiff writes RD8. The value of that result is UNRESOLVED.
for name in ("v_absdiff_i32", "v_absdiff_u32", "v_add_i32", "v_add_u32",
             "v_sub_i32", "v_sub_u32", "v_subrev_u32"):
    machine_op(name, format="vop2_carry", can_eliminate=True)

# RD8 in vop2_carry_in is read and written. The compiler uses these forms
# when the incoming mask has no other reader and the outgoing mask is dead.
for name in ("v_addc_u32", "v_subb_u32"):
    machine_op(name, 
               
               format="vop2_carry_in", can_eliminate=True)

for name in ("v_cmp_eq_f32", "v_cmp_eq_i32", "v_cmp_eq_u32",
             "v_cmp_f_f32", "v_cmp_f_i32", "v_cmp_f_u32",
             "v_cmp_ge_f32", "v_cmp_ge_i32", "v_cmp_ge_u32",
             "v_cmp_gt_f32", "v_cmp_gt_i32", "v_cmp_gt_u32",
             "v_cmp_le_f32", "v_cmp_le_i32", "v_cmp_le_u32",
             "v_cmp_lg_f32", "v_cmp_lg_i32", "v_cmp_lg_u32",
             "v_cmp_lt_f32", "v_cmp_lt_i32", "v_cmp_lt_u32",
             "v_cmp_neq_f32", "v_cmp_nge_f32", "v_cmp_ngt_f32",
             "v_cmp_nle_f32", "v_cmp_nlg_f32", "v_cmp_nlt_f32",
             "v_cmp_o_f32", "v_cmp_tru_f32", "v_cmp_tru_i32",
             "v_cmp_tru_u32", "v_cmp_u_f32", "v_cmpclass_f16",
             "v_cmpclass_f32"):
    # The destination may be a lane-mask register (the ordinary predicate
    # form) or an SGPR, in which case the hardware writes the 32-bit lane mask
    # into it -- that is the ballot form: "v_cmp.ne.i32 p0, s6, zero, v0"
    # encodes RD8 = 6 = s6.
    machine_op(name, 
               
               format="vop2_compare", can_eliminate=True)

for name in (
    "v_cmp_eq_f16", "v_cmp_eq_i16", "v_cmp_eq_u16",
    "v_cmp_f_f16", "v_cmp_f_i16", "v_cmp_f_u16",
    "v_cmp_ge_f16", "v_cmp_ge_i16", "v_cmp_ge_u16",
    "v_cmp_gt_f16", "v_cmp_gt_i16", "v_cmp_gt_u16",
    "v_cmp_le_f16", "v_cmp_le_i16", "v_cmp_le_u16",
    "v_cmp_lg_f16", "v_cmp_lg_i16", "v_cmp_lg_u16",
    "v_cmp_lt_f16", "v_cmp_lt_i16", "v_cmp_lt_u16",
    "v_cmp_neq_f16", "v_cmp_nge_f16", "v_cmp_ngt_f16",
    "v_cmp_nle_f16", "v_cmp_nlg_f16", "v_cmp_nlt_f16",
    "v_cmp_o_f16", "v_cmp_tru_f16", "v_cmp_tru_i16",
    "v_cmp_tru_u16", "v_cmp_u_f16",
):
    # The destination may be a lane-mask register (the ordinary predicate
    # form) or an SGPR, in which case the hardware writes the 32-bit lane mask
    # into it -- that is the ballot form: "v_cmp.ne.i32 p0, s6, zero, v0"
    # encodes RD8 = 6 = s6.
    machine_op(name, 
               
               format="vop2_compare", can_eliminate=True)

for name in (
    "v_cmp_imm_eq_f16", "v_cmp_imm_f_f16", "v_cmp_imm_ge_f16",
    "v_cmp_imm_gt_f16", "v_cmp_imm_le_f16", "v_cmp_imm_lg_f16",
    "v_cmp_imm_lt_f16", "v_cmp_imm_neq_f16", "v_cmp_imm_nge_f16",
    "v_cmp_imm_ngt_f16", "v_cmp_imm_nle_f16", "v_cmp_imm_nlg_f16",
    "v_cmp_imm_nlt_f16", "v_cmp_imm_o_f16", "v_cmp_imm_tru_f16",
    "v_cmp_imm_u_f16",
    "v_cmp_imm_eq_i16", "v_cmp_imm_f_i16", "v_cmp_imm_ge_i16",
    "v_cmp_imm_gt_i16", "v_cmp_imm_le_i16", "v_cmp_imm_lg_i16",
    "v_cmp_imm_lt_i16", "v_cmp_imm_tru_i16",
    "v_cmp_imm_eq_u16", "v_cmp_imm_f_u16", "v_cmp_imm_ge_u16",
    "v_cmp_imm_gt_u16", "v_cmp_imm_le_u16", "v_cmp_imm_lg_u16",
    "v_cmp_imm_lt_u16", "v_cmp_imm_tru_u16",
    "v_cmp_imm_eq_f32", "v_cmp_imm_f_f32", "v_cmp_imm_ge_f32",
    "v_cmp_imm_gt_f32", "v_cmp_imm_le_f32", "v_cmp_imm_lg_f32",
    "v_cmp_imm_lt_f32", "v_cmp_imm_neq_f32", "v_cmp_imm_nge_f32",
    "v_cmp_imm_ngt_f32", "v_cmp_imm_nle_f32", "v_cmp_imm_nlg_f32",
    "v_cmp_imm_nlt_f32", "v_cmp_imm_o_f32", "v_cmp_imm_tru_f32",
    "v_cmp_imm_u_f32",
    "v_cmp_imm_eq_i32", "v_cmp_imm_f_i32", "v_cmp_imm_ge_i32",
    "v_cmp_imm_gt_i32", "v_cmp_imm_le_i32", "v_cmp_imm_lg_i32",
    "v_cmp_imm_lt_i32", "v_cmp_imm_tru_i32",
    "v_cmp_imm_eq_u32", "v_cmp_imm_f_u32", "v_cmp_imm_ge_u32",
    "v_cmp_imm_gt_u32", "v_cmp_imm_le_u32", "v_cmp_imm_lg_u32",
    "v_cmp_imm_lt_u32", "v_cmp_imm_tru_u32",
):
    machine_op(name, 
               format="vop_imm_compare", can_eliminate=True)

for name in ("v_bitalign_b32", "v_bytealign_b32", "v_byteperm_b32",
             "v_cubeface_f32", "v_cubema_f32", "v_cubes_f32",
             "v_cubet_f32",
             "v_fma_f32", "v_fma_legacy_f32", "v_mad_i32",
             "v_mad24_i32", "v_mad24_u32", "v_mad_u32",
             "v_max3_f32", "v_max3_i32", "v_max3_u32", "v_med3_f32",
             "v_med3_i32", "v_med3_u32", "v_min3_f32", "v_min3_i32",
             "v_min3_u32", "v_movindex_b32", "v_pack_i8_i32",
             "v_pack_u8_f32", "v_pack_u8_u32", "v_bfe_i32", "v_bfe_u32",
             "v_bfi_b32"):
    machine_op(name, 
               format="vop3",
               can_eliminate=True)

machine_op("v_select_b32", 
           
           format="vop3_select", can_eliminate=True)

# 64-bit tuple forms. Each pair occupies two consecutive, even-aligned
# registers; the pair base goes into the same selector field as a single
# register (the x2 layout annotation is naming only). Source pairs are
# materialized by isel before selection, so pack only accepts aligned VGPR
# pairs or an inline constant replicated across both halves.
for name in ("v_fcvt_f64_f32", "v_fcvt_f64_i32", "v_fcvt_f64_u32"):
    machine_op(name, 
               format="vop1_wide_dst", can_eliminate=True,
               def_group_size=2, def_group_alignment=2)
for name in ("v_fcvt_f32_f64", "v_fcvt_i32_f64", "v_fcvt_u32_f64"):
    machine_op(name, 
               format="vop1_wide_src", can_eliminate=True)
for name in ("v_ceil_f64", "v_floor_f64", "v_fract_f64", "v_frexp_mant_f64",
             "v_rcp_f64", "v_rndne_f64", "v_rsq_f64", "v_sqrt_f64",
             "v_trunc_f64"):
    machine_op(name, 
               format="vop1_wide", can_eliminate=True,
               def_group_size=2, def_group_alignment=2)
machine_op("v_frexp_exp_i32_f64", 
           format="vop1_wide_src",
           can_eliminate=True)
for name in ("v_add_f64", "v_mul_f64", "v_min_f64", "v_max_f64"):
    machine_op(name, 
               
               format="vop2_wide", can_eliminate=True,
               def_group_size=2, def_group_alignment=2)
# The 64-bit shift forms read the value as an aligned pair through the first
# source slot and the 32-bit count through the second; the count is masked to
# six bits.
for name in ("v_sll_b64", "v_sra_b64", "v_srl_b64"):
    machine_op(name, 
               
               format="vop2_wide_mixed", can_eliminate=True,
               def_group_size=2, def_group_alignment=2)
machine_op("v_fma_f64", 
           
           format="vop3_wide", can_eliminate=True,
           def_group_size=2, def_group_alignment=2)
# Put the accumulator pair first so the existing source-group allocator
# keeps both words contiguous. A and B each supply one packed VGPR.
for a in ("i8", "u8"):
    for b in ("i8", "u8"):
        machine_op(f"v_mma_8816_{a}_{b}_i32", format="mma_8816",
                   def_group_size=2, def_group_alignment=2,
                   src_group_size=2, src_group_alignment=2, can_eliminate=True)
        machine_op(f"v_mma_323216_{a}_{b}_i32", format="mma_323216",
                   def_group_size=32, def_group_alignment=4,
                   src_group_size=40, src_group_alignment=4, can_eliminate=True)

# Two-address vector multiply-accumulate: the destination register is also
# the implicit addend source, which is modeled as the third explicit source.
machine_op("v_mac_f32", 
           
           format="vop2_two_address", can_eliminate=True, two_address_src=2)
machine_op("v_mac_imm_f32", 
           
           format="vop_imm_two_address", can_eliminate=True,
           two_address_src=2)
# The LCO dp4a template reads s0 as its accumulator. Model this fixed read
# so scheduling preserves it across graphics ABI writes.
for name in ("v_dp4a_i8_i8_i32", "v_dp4a_i8_u8_i32",
             "v_dp4a_u8_i8_i32", "v_dp4a_u8_u8_i32"):
    machine_op(name, format="vop2_dp4a", can_eliminate=True)
for name in ("v_cmp_eq_f64", "v_cmp_neq_f64", "v_cmp_lt_f64",
             "v_cmp_ge_f64", "v_cmp_o_f64", "v_cmp_u_f64",
             "v_cmp_eq_i64", "v_cmp_lg_i64",
             "v_cmp_lt_i64", "v_cmp_ge_i64", "v_cmp_eq_u64",
             "v_cmp_lg_u64", "v_cmp_lt_u64", "v_cmp_ge_u64"):
    machine_op(name, 
               format="vop2_wide_compare", can_eliminate=True)

for name in ("v_absdiff_imm_i32", "v_absdiff_imm_u32", "v_add_imm_f32",
             "v_add_imm_u32", "v_and_imm_b32", "v_copysign_imm_f32",
             "v_ldexp_imm_f32", "v_max_imm_f32", "v_max_imm_i32",
             "v_max_imm_u32", "v_min_imm_f32", "v_min_imm_i32",
             "v_min_imm_u32", "v_mul24_imm_i32", "v_mul24_imm_u32",
             "v_mul_hi_imm_i32", "v_mul_hi_imm_u32",
             "v_mul24_hi_imm_i32", "v_mul24_hi_imm_u32", "v_mul_imm_f32",
             "v_mul_imm_i32", "v_mul_imm_u32", "v_mul_legacy_imm_f32",
             "v_or_imm_b32", "v_pack_imm_f16rtz_f32",
             "v_pack_imm_snorm16_f32", "v_pack_imm_unorm16_f32",
             "v_pack_imm_i16_i32", "v_pack_imm_u16_u32",
             "v_rotrrev_imm_b32", "v_sllrev_imm_b32",
             "v_srarev_imm_b32", "v_srlrev_imm_b32", "v_sub_imm_f32",
             "v_sub_imm_u32", "v_subrev_imm_f32", "v_subrev_imm_u32",
             "v_xnor_imm_b32", "v_xor_imm_b32"):
    machine_op(name, 
               format="vop_imm_binary", can_eliminate=True)

# LG200 graphics ABI subset.  Constants are explicit IR operands so the packer
# can reject values outside the encoded fields.
machine_op("load_s_flat_w4", 
           format="load_s_flat_w4",
           def_group_size=4, def_group_alignment=4,
           src_group_size=2, src_group_alignment=2)
machine_op("load_s_flat_w8", 
           format="load_s_flat_w8",
           def_group_size=8, def_group_alignment=8,
           src_group_size=2, src_group_alignment=2)
# The four leading sources are one buffer descriptor record, and the row names
# only its base register: the hardware reads base, base+1, base+2 and base+3.
# The group has to be declared as such, exactly like the flat rows' address
# pair, or the allocator is free to scatter the four words and the encoded base
# then silently names four unrelated registers.
machine_op("load_s_buff_w1", defs=(SGPR,),
           srcs=(SGPR, SGPR, SGPR, SGPR, CONSTANT), format="load_s_buff",
           src_group_size=4, src_group_alignment=4)
machine_op("load_s_buff_w4", defs=(SGPR, SGPR, SGPR, SGPR),
           srcs=(SGPR, SGPR, SGPR, SGPR, CONSTANT), format="load_s_buff",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
for name, components in (("load_v_buff_b32", 1), ("load_v_buff_b64", 2),
                         ("load_v_buff_b96", 3), ("load_v_buff_b128", 4)):
    machine_op(name, defs=(VGPR,) * components,
               srcs=(VGPR, SGPR, CONSTANT), format="load_v_buff",
               def_group_size=components if components > 1 else 0,
               def_group_alignment=components if components in (2, 4) else 0)
for name in ("load_v_buff_i8", "load_v_buff_u8"):
    # These carry RK8 + RJ8x4 + VD8 + UO12 and *no index operand*.  RK8 is the
    # zero source, exactly as in the 32-bit load, so the IR names the four-SGPR
    # descriptor base and the constant offset only.
    machine_op(name, 
               format="load_v_buff_subword")
for name in ("load_v_buff_i16", "load_v_buff_u16"):
    machine_op(name, defs=(VGPR,), srcs=(VGPR, SGPR, CONSTANT),
               format="load_v_buff")
for name, components in (("store_v_buff_b32", 1), ("store_v_buff_b64", 2),
                         ("store_v_buff_b96", 3), ("store_v_buff_b128", 4)):
    # The buffer store's data lanes are one packed operand group, exactly like
    # the flat store and the buffer load: the packer rejects scattered
    # registers, so the allocator has to satisfy the same contract.  Without
    # the metadata a tuple consumer that legitimately lost its def group (the
    # robust texel fetch mask/fill) only fails later, at pack time.
    machine_op(name, srcs=(VGPR,) * components + (VGPR, SGPR, CONSTANT),
               format="store_v_buff",
               src_group_size=components if components > 1 else 0,
               src_group_alignment=(components if components not in (1, 3)
                                    else (1 if components == 3 else 0)))
# Streamout-store variant: the byte-line flags (offen + bl1 + bl2, 0x29e0d000
# family) travel through the slot-2 descriptor.
op("store_v_buff_b128_xfb", machine="store_v_buff_b128",
   srcs=(VGPR,) * 4 + (VGPR, SGPR, CONSTANT),
   format="store_v_buff_bl", src_group_size=4, src_group_alignment=4)
# The 8-bit store names its byte offset in RA8 ("VQ8 on the loads, RA8 on the
# store"), so its IR shape is the 32-bit store's: (data VGPR, byte-offset VGPR,
# four-SGPR descriptor, constant offset).
machine_op("store_v_buff_b8", srcs=(VGPR, VGPR, SGPR, CONSTANT),
           format="store_v_buff_subword")
machine_op("store_v_buff_b16", srcs=(VGPR, VGPR, SGPR, CONSTANT),
           format="store_v_buff")
for components in range(1, 5):
    machine_op(f"load_v_buff_fmtdesc_c{components}",
               defs=(VGPR,) * components, srcs=(VGPR, SGPR, CONSTANT),
               format="load_v_buff_fmtdesc",
               def_group_size=components if components > 1 else 0,
               def_group_alignment=components if components in (2, 4) else 0)

# LG200's PS buffer atomics are two-address read/modify/write operations: VD is
# both the incoming data and the returned old value.  The
# scalar offset is encoded in RK8, the four-SGPR descriptor in RJ8x4, and the
# vector-address field is the architectural zero source (no offen/idxen).
# Compare-swap consumes the adjacent VD pair (compare, replacement) and
# returns the old value in the first lane.
for name in ("atomic_v_buff_add_i32", "atomic_v_buff_and_b32",
             "atomic_v_buff_or_b32", "atomic_v_buff_xor_b32",
             "atomic_v_buff_swap_b32", "atomic_v_buff_sub_i32",
             "atomic_v_buff_min_i32", "atomic_v_buff_min_u32",
             "atomic_v_buff_max_i32", "atomic_v_buff_max_u32",
             "atomic_v_buff_inc_u32", "atomic_v_buff_dec_u32"):
    machine_op(name, 
               
               format="atomic_v_buff", two_address_src=0)
machine_op("atomic_v_buff_cmpswap_b32", 
           
           format="atomic_v_buff_cmpswap", def_group_size=2,
           def_group_alignment=2, two_address_src=0)

for name in ("atomic_v_buff_add_i64", "atomic_v_buff_and_b64",
             "atomic_v_buff_or_b64", "atomic_v_buff_xor_b64",
             "atomic_v_buff_swap_b64", "atomic_v_buff_sub_i64",
             "atomic_v_buff_min_i64", "atomic_v_buff_min_u64",
             "atomic_v_buff_max_i64", "atomic_v_buff_max_u64",
             "atomic_v_buff_inc_u64", "atomic_v_buff_dec_u64"):
    machine_op(name, 
               
               format="atomic_v_buff_wide", def_group_size=2,
               def_group_alignment=2, two_address_src=0,
               src_group_size=2, src_group_alignment=2)
machine_op("atomic_v_buff_cmpswap_b64", 
           
           format="atomic_v_buff_cmpswap_wide", def_group_size=4,
           def_group_alignment=4, two_address_src=0,
           src_group_size=4, src_group_alignment=4)

# The flat/global load/store tuple uses a complete absolute 64-bit
# VGPR address and a zero SGPR pair.  The address group is materialized by a
# grouped parallel copy before selection, so the packer can enforce it even
# where the data group occupies the opcode's primary grouping metadata.
for name in ("load_v_flat_i8", "load_v_flat_u8",
             "load_v_flat_i16", "load_v_flat_u16",
             "load_v_flat_b32"):
    machine_op(name, defs=(VGPR,),
               srcs=(VGPR,) * 2 + (SGPR | CONSTANT,) * 2,
               format="load_v_flat", src_group_size=2,
               src_group_alignment=2)
for name, components in (("load_v_flat_b64", 2),
                         ("load_v_flat_b96", 3),
                         ("load_v_flat_b128", 4)):
    machine_op(name, defs=(VGPR,) * components,
               srcs=(VGPR,) * 2 + (SGPR | CONSTANT,) * 2,
               format="load_v_flat", def_group_size=components,
               def_group_alignment=components if components != 3 else 1,
               src_group_size=2, src_group_alignment=2)

for name, components in (("store_v_flat_b8", 1),
                         ("store_v_flat_b16", 1),
                         ("store_v_flat_b32", 1),
                         ("store_v_flat_b64", 2),
                         ("store_v_flat_b96", 3),
                         ("store_v_flat_b128", 4)):
    machine_op(name,
               srcs=(VGPR,) * components + (VGPR,) * 2 + (SGPR | CONSTANT,) * 2,
               format="store_v_flat",
               src_group_size=components if components > 1 else 0,
               src_group_alignment=(components if components not in (1, 3)
                                    else (1 if components == 3 else 0)))

# The flat/global atomic tuple keeps data and old-value-out in independent
# fields.  VJ is a complete absolute 64-bit VGPR address and RK is a zero SGPR
# pair; neither bl modifier participates in the validated PS carrier.
# vdata semantics (VD8 = data-in + old-out): the first source is tied to the
# def register so the RMW data slot is defined.
for name in ("atomic_v_flat_add_i32", "atomic_v_flat_and_b32",
             "atomic_v_flat_or_b32", "atomic_v_flat_xor_b32",
             "atomic_v_flat_swap_b32", "atomic_v_flat_sub_i32",
             "atomic_v_flat_min_i32", "atomic_v_flat_min_u32",
             "atomic_v_flat_max_i32", "atomic_v_flat_max_u32",
             "atomic_v_flat_inc_u32", "atomic_v_flat_dec_u32"):
    machine_op(name, 
               
               format="atomic_v_flat", two_address_src=0)
machine_op("atomic_v_flat_cmpswap_b32", 
           
           format="atomic_v_flat_cmpswap", src_group_size=2,
           src_group_alignment=2, two_address_src=0)

for name in ("atomic_v_flat_add_i64", "atomic_v_flat_and_b64",
             "atomic_v_flat_or_b64", "atomic_v_flat_xor_b64",
             "atomic_v_flat_swap_b64", "atomic_v_flat_sub_i64",
             "atomic_v_flat_min_i64", "atomic_v_flat_min_u64",
             "atomic_v_flat_max_i64", "atomic_v_flat_max_u64",
             "atomic_v_flat_inc_u64", "atomic_v_flat_dec_u64"):
    machine_op(name, 
               
               format="atomic_v_flat_wide", def_group_size=2,
               def_group_alignment=2, src_group_size=2,
               src_group_alignment=2, two_address_src=0)
machine_op("atomic_v_flat_cmpswap_b64", 
           
           format="atomic_v_flat_cmpswap_wide", def_group_size=2,
           def_group_alignment=2, src_group_size=4,
           src_group_alignment=4)

machine_op("load_sm_interp", 
           format="load_sm_interp")

# Workgroup shared-memory loads and stores.
#
# Operand model:
#
#   load.sm.b32 p2, v17, v16   VD8=v17 (dest)  VJ8=v16 (byte address)
#   store.sm.b32 p2, v14, v15  VJ8=v14 (data)  VK8=v15 (byte address)
#
# so the address is an ordinary byte offset in a VGPR (the compiler scales a
# dword index by 4), the execution mask is an explicit pN operand, and no
# shared base register appears - the launch supplies the segment.  VGPR pairs
# are the wide forms' data/address, hence the group metadata below.
# The address stays a single VGPR even for the wide forms
# (`load.sm.b64 p0, v[0:1], v0` - a register pair of results addressed by one
# byte offset), so only the data operand grows.
#
# The PJ2 execution-mask field is written once, centrally, by
# lco_pack_instruction() from struct lco_instr.pj2, through the opcode's own
# LG200 field description: its bit position follows the layout (vop HI[13:12],
# most other layouts HI[17:16], sio HI[21:20]) and must not be duplicated per
# packer.  PJ2 is a 2-bit *predicate register* selector (p0-p3), not an SGPR
# number - passing a lane-mask SSA through it would substitute an SGPR index
# for a predicate index and silently select the wrong mask.  The field defaults
# to 0 (p0, the ordinary full execution mask).
for name in ("load_sm_u8", "load_sm_i8",
             "load_sm_u16", "load_sm_i16",
             "load_sm_b32"):
    machine_op(name, defs=(VGPR,), srcs=(VGPR,), format="sm_mem")
machine_op("load_sm_b64", defs=(VGPR,) * 2, srcs=(VGPR,),
           format="sm_mem", def_group_size=2, def_group_alignment=2)
for name in ("store_sm_b8", "store_sm_b16", "store_sm_b32"):
    machine_op(name, srcs=(VGPR, VGPR), format="sm_mem")
machine_op("store_sm_b64", srcs=(VGPR,) * 2 + (VGPR,),
           format="sm_mem", src_group_size=2, src_group_alignment=2)
# Workgroup shared-memory atomics.
#
# For `atomic.sm.add.u32 p0, a, b, c` the printed slots map a -> VD8 (old
# value), b -> VJ8 (the operand/data), c -> VK8 (byte address).
#
# The compare-swap family additionally has VA8; its split between the expected
# and the desired value is not established, so those rows carry the operand and
# the packer refuses to guess which is which.
_SM_ATOMIC_B32 = (
   ("atomic_sm_swap_b32",),
   ("atomic_sm_add_u32",),
   ("atomic_sm_sub_u32",),
   ("atomic_sm_rsub_u32",),
   ("atomic_sm_min_i32",),
   ("atomic_sm_min_u32",),
   ("atomic_sm_max_i32",),
   ("atomic_sm_max_u32",),
   ("atomic_sm_and_b32",),
   ("atomic_sm_or_b32",),
   ("atomic_sm_xor_b32",),
   ("atomic_sm_inc_u32",),
   ("atomic_sm_dec_u32",),
)
for (name,) in _SM_ATOMIC_B32:
    machine_op(name, defs=(VGPR,), srcs=(VGPR, VGPR), format="sm_atomic")

_SM_ATOMIC_B64 = (
   "atomic_sm_swap_b64", "atomic_sm_add_u64", "atomic_sm_sub_u64",
   "atomic_sm_rsub_u64", "atomic_sm_min_i64", "atomic_sm_min_u64",
   "atomic_sm_max_i64", "atomic_sm_max_u64", "atomic_sm_and_b64",
   "atomic_sm_or_b64", "atomic_sm_xor_b64", "atomic_sm_inc_u64",
   "atomic_sm_dec_u64",
)
for name in _SM_ATOMIC_B64:
    machine_op(name, defs=(VGPR,) * 2, srcs=(VGPR,) * 2 + (VGPR,),
               format="sm_atomic", def_group_size=2, def_group_alignment=2,
               src_group_size=2, src_group_alignment=2)

# Shared-memory compare-swap.  Five operands are printed,
# `atomic.sm.cmpswap.eq.u32 p0, a, b, c, d`, and the text slots map to fields
# slot2->VD8, slot3->VJ8, slot4->VA8, slot5->VK8 (p0, v1, v2, v3, v4 ->
# 03040201).  atomic_cmpxchg(&arr[i], 0xaaaa0001u, 0xbbbb0002u) emits
#
#    v_mov v1, s3      ; s3 = 0xaaaa0001 (expected/compare)
#    v_mov v2, s2      ; s2 = 0xbbbb0002 (desired/new)
#    atomic.sm.cmpswap.eq.u32 p0, v0, v0, v1, v2     -> 01020000
#
# so VJ8 = byte address, VA8 = expected, VK8 = desired, VD8 = old value out.
# The assignment is positional: swapping the two source constants moves them to
# the opposite fields.  The 64-bit form keeps a single address VGPR and pairs on
# VD8/VA8/VK8.
machine_op("atomic_sm_cmpswap_eq_u32", defs=(VGPR,), srcs=(VGPR, VGPR, VGPR),
           format="sm_atomic_cmpswap")
# Five sources: an expected pair, a desired pair, then one address VGPR.
machine_op("atomic_sm_cmpswap_eq_u64", defs=(VGPR,) * 2,
           srcs=(VGPR,) * 2 + (VGPR,) * 2 + (VGPR,),
           format="sm_atomic_cmpswap", def_group_size=2,
           def_group_alignment=2, src_group_size=2, src_group_alignment=2)

machine_op("v_interp_1_f32", 
           format="v_interp_1_f32")
# The destination is an in-place source in the printed LG200 form. Keeping it
# as a source preserves the dependency until two-address IR support is added.
machine_op("v_interp_2_f32", srcs=(VGPR, VGPR, VGPR),
           format="v_interp_2_f32")
# Flat interpolation is likewise an in-place operation: the destination and
# coefficient operands name the same VGPR.
machine_op("v_interp_mov_b32", srcs=(VGPR, SGPR, VGPR),
           format="v_interp_mov_b32")

machine_op("samp", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp",
           def_group_size=4, def_group_alignment=4,
           src_group_size=3)
# Border sampling (clamp mode BORDER) uses the dedicated samp_b opcode;
# plain samp with a border clamp returns the in-bounds texel on hardware.
machine_op("samp_b", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_b",
           def_group_size=4, def_group_alignment=4,
           src_group_size=3)
# Constant 2D texel offsets are packed into the first VGPR, followed by the
# two normalized coordinates.
machine_op("samp_o", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp",
           def_group_size=4, def_group_alignment=4,
           src_group_size=3)
# Shadow-compare sampling shares the ordinary sample layout; the third VGPR
# carries the reference value and the opcode field selects the compare form.
machine_op("samp_c", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=3)
# LG200 explicit-gradient sampling consumes a target-dependent consecutive
# address tuple: ddx, then ddy, then normalized coordinates.  The hardware
# reads 3/6/9 VGPRs for 1D/2D/3D. Keep the unpadded 2D tuple distinct.
machine_op("samp_d", defs=(VGPR,) * 4,
           srcs=(VGPR,) * 9 + (SGPR, SGPR), format="samp_d",
           def_group_size=4, def_group_alignment=4,
           src_group_size=9)
op("samp_d_w6", machine="samp_d", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 6 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=6)
# The 2D gradient-offset form prepends the packed offset to the effective
# seven-value tuple: {offset, ddx.xy, ddy.xy, coord.xy}.
machine_op("samp_d_o", defs=(VGPR,) * 4,
           srcs=(VGPR,) * 9 + (SGPR, SGPR), format="samp_d",
           def_group_size=4, def_group_alignment=4,
           src_group_size=9)
op("samp_d_o_w7", machine="samp_d_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 7 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=7)
# textureGradOffset(sampler3D, coord, ddx, ddy, ivec3(1,-2,1)) emits
#   v0 = 0x00013e01 (packed offset)  v1-v3 = ddx  v4-v6 = ddy  v7-v9 = coord
#   samp_d_o p0, v0-v3, v0-v9, s16-s23, s4-s7, dmask:1111
# i.e. a ten-slot {offset, ddx.xyz, ddy.xyz, coord.xyz} window, one wider than
# the 2D form.  Same machine encoding; only the carrier window grows.
op("samp_d_o_w10", machine="samp_d_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 10 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=10)
# Shadow explicit gradients use the LG200 tuple: the compare reference is
# first, followed by ddx, ddy, and coordinates.
machine_op("samp_c_d", defs=(VGPR,) * 4,
           srcs=(VGPR,) * 9 + (SGPR, SGPR), format="samp_d",
           def_group_size=4, def_group_alignment=4,
           src_group_size=9)
# Plain shadow gradients use target-sized windows.  The hardware reads
# {compare, ddx, ddy, x} for 1D and {compare, ddx.xy, ddy.xy, x, y} for 2D;
# the machine opcode remains samp_c_d, but the selector must preserve these
# source widths so the sampler does not consume padded registers.
op("samp_c_d_w4", machine="samp_c_d", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 4 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=4)
op("samp_c_d_w7", machine="samp_c_d", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 7 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=7)
# Explicit-level sampling keeps the normalized coordinate tuple and sampler.
# The LOD immediately follows the target-dependent coordinates.
machine_op("samp_l", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# Shadow explicit-level sampling uses the same coordinate/LOD tuple with a
# leading compare value: {compare, x, y, lod}.  The LG200 encoding selects
# the compare+LOD opcode while retaining the common samp_l packing contract.
machine_op("samp_c_l", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# 1D shadow explicit-level form: {compare, x, lod} in a three-slot window
# (samp_c_l p0, v0, v0-v2 with v0=compare, v1=x, v2=lod).
op("samp_c_l_w3", machine="samp_c_l", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
   def_group_size=4, def_group_alignment=4,
   src_group_size=3)
# Array shadow explicit-level sampling inserts the layer between the 2D
# coordinates and the LOD: {compare, x, y, layer, lod}.  The LG200 machine
# opcode remains samp_c_l; this alias keeps the wider carrier window explicit
# for register allocation and descriptor-tail packing.
op("samp_c_l_2d_array", machine="samp_c_l", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5, src_group_alignment=4)
# Bias sampling beyond the plain 2D form follows the build_samp() modifier
# convention: compare/bias/offset lead the tuple, the coordinate tuple follows,
# and array forms put the layer after the spatial slots.  samp_b keeps the
# 3-slot {bias,x,y} 1D/2D carrier; these aliases widen the register window for
# the remaining GL targets.
op("samp_b_w4", machine="samp_b", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_b",
   def_group_size=4, def_group_alignment=4,
   src_group_size=4, src_group_alignment=4)
# Shadow-compare bias form: {compare, bias, x, y}.
machine_op("samp_c_b", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# 1D shadow-compare bias form: {compare, bias, x}.  The VJ8 tuple window is
# three registers with the same samp_c_b machine opcode; only the window width
# shrinks.
op("samp_c_b_w3", machine="samp_c_b", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=3)
# Wider shadow-bias windows: {compare, bias, x, y, z} (cube shadow) and
# {compare, bias, s, t, layer} (array shadow).
op("samp_c_b_w5", machine="samp_c_b", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5, src_group_alignment=4)
# Shadow compare+bias+offset form: {offset, bias, compare, x[, y]}.  The 1D
# window is four slots, the 2D window five.
machine_op("samp_c_b_o", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
op("samp_c_b_o_w5", machine="samp_c_b_o", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5)
# Array shadow plain sample: {compare, s, t, layer}.
op("samp_c_2d_array", machine="samp_c", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=4, src_group_alignment=4)
# Shadow-compare offset form: {compare, packed_offset, x, y}.
machine_op("samp_c_o", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# Shadow gradient + offset (textureGradOffset with a sampler2DShadow): the
# packed offset leads, the compare rides second, then ddx.xy, ddy.xy and the
# coordinates in an eight-slot window.
machine_op("samp_c_d_o", defs=(VGPR,) * 4,
           srcs=(VGPR,) * 8 + (SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=8)
# Array shadow gradient carriers append the array layer to the non-array
# tuples.  Keep the source window exact: the sampler reads only the
# target-specific consecutive VGPR range (1D array: five slots, 2D array:
# eight slots), while the encoded opcode remains samp_c_d[_o].
op("samp_c_d_w5", machine="samp_c_d", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 5 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5)
op("samp_c_d_w8", machine="samp_c_d", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 8 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=8)
op("samp_c_d_o_w6", machine="samp_c_d_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 6 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=6)
op("samp_c_d_o_w9", machine="samp_c_d_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 9 + (SGPR, SGPR), format="samp_d",
   def_group_size=4, def_group_alignment=4,
   src_group_size=9)
# Shadow explicit-LOD + offset (textureLodOffset with a sampler2DShadow):
# {offset, compare, x, y, lod} in a five-slot window.
machine_op("samp_c_l_o", defs=(VGPR,) * 4,
           srcs=(VGPR,) * 5 + (SGPR, SGPR), format="samp_c",
           def_group_size=4, def_group_alignment=4,
           src_group_size=5, src_group_alignment=4)
# 1D shadow explicit-LOD offset:
# textureLodOffset(sampler1DShadow, vec3, lod, offset) is a four-slot
# {offset, compare, x, lod} window on the same carrier.
op("samp_c_l_o_w4", machine="samp_c_l_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 4 + (SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=4, src_group_alignment=4)
# 1D array shadow LOD+offset retains the layer before the LOD:
# {offset, compare, x, layer, lod} (sampler1DArrayShadow).
op("samp_c_l_o_w5_array", machine="samp_c_l_o", defs=(VGPR,) * 4,
   srcs=(VGPR,) * 5 + (SGPR, SGPR), format="samp_c",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5, src_group_alignment=4)
# Explicit-level offset for 3D {offset, x, y, z, lod} and 2D arrays
# {offset, s, t, layer, lod}.
op("samp_l_o_w5", machine="samp_l_o", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5, src_group_alignment=4)
# Bias+offset form: a four-slot window; the packed offset leads and the bias
# rides second.
machine_op("samp_b_o", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_b",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# 1D bias+offset form: {offset, bias, x} in a three-slot window (samp_b_o with
# a v0-v2 tuple for a 1D textureOffset + bias).
op("samp_b_o_w3", machine="samp_b_o", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_b",
   def_group_size=4, def_group_alignment=4,
   src_group_size=3)
# 3D bias+offset form: {offset, bias, x, y, z} in a five-slot window.
op("samp_b_o_w5", machine="samp_b_o", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_b",
   def_group_size=4, def_group_alignment=4,
   src_group_size=5)
# Widened plain-offset window for 3D {o,x,y,z} and 2D-array
# {o,s,t,layer} targets.
op("samp_o_w4", machine="samp_o", defs=(VGPR,) * 4,
   srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp",
   def_group_size=4, def_group_alignment=4,
   src_group_size=4, src_group_alignment=4)
# The 2D explicit-level offset tuple is {packed_offset, x, y, lod}.
machine_op("samp_l_o", defs=(VGPR,) * 4,
           srcs=(VGPR, VGPR, VGPR, VGPR, SGPR, SGPR), format="samp_l",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)
# LG200 gather forms.  All 24 machine mnemonics share the same tex-gather
# encoding, but the PS carrier consumes a suffix-dependent coordinate window.
# The encoded form stores only the VJ base register, so the carrier's source
# window is part of the LCO register contract even though it is not an encoded
# field.  Keep both plain 2D and 2D-array aliases in the IR so the selector can
# choose only source placements with a defined Vulkan contract.
_GATHER_MNEMONICS = (
    "gather", "gather_b", "gather_b_cl", "gather_b_cl_o", "gather_b_o",
    "gather_c", "gather_c_b", "gather_c_b_cl", "gather_c_b_cl_o",
    "gather_c_b_o", "gather_c_cl", "gather_c_cl_o", "gather_c_l",
    "gather_c_l_o", "gather_c_lz", "gather_c_lz_o", "gather_c_o",
    "gather_cl", "gather_cl_o", "gather_l", "gather_l_o", "gather_lz",
    "gather_lz_o", "gather_o",
)


def _gather_tuple_width(mnemonic, is_array):
    """Return the carrier VGPR window for a gather mnemonic.

    build_samp() places compare/bias/offset before {s,t}, then clamp/LOD after
    it.  Array forms add the layer between {s,t} and the trailing modifier
    slots.  This width is metadata for register allocation and packing; the
    hardware encoding still carries only the VJ base.
    """
    width = 2 + int(is_array)  # normalized s,t[,layer]
    if "_c_" in mnemonic or mnemonic.endswith("_c"):
        width += 1             # compare reference
    if "_b" in mnemonic or mnemonic.endswith("_b"):
        width += 1             # bias
    if "_o" in mnemonic or mnemonic.endswith("_o"):
        width += 1             # packed offset
    if "_cl" in mnemonic:
        width += 1             # clamp
    if "_l" in mnemonic and "_cl" not in mnemonic:
        width += 1             # explicit/zero LOD
    return width


for _gather_mnemonic in _GATHER_MNEMONICS:
    _gather_machine = _gather_mnemonic
    for _gather_array in (False, True):
        _gather_name = _gather_mnemonic + ("_2d_array" if _gather_array
                                           else "_2d")
        _gather_width = _gather_tuple_width(_gather_mnemonic, _gather_array)
        op(_gather_name, machine=_gather_machine, defs=(VGPR,) * 4,
           srcs=(VGPR,) * _gather_width + (SGPR, SGPR), format="gather",
           def_group_size=4, def_group_alignment=4,
           src_group_size=_gather_width)
# Integer texel fetch reads through an image tuple without a sampler.  LG200
# consumes target-dependent coordinates followed immediately by the LOD:
# {x,lod}, {x,y,lod}, or {x,y,z-or-layer,lod}.
machine_op("load_v_tex_mip", 
           format="load_v_tex_mip",
           def_group_size=4, def_group_alignment=4,
           src_group_size=4, src_group_alignment=4)

machine_op("siowrrot_imm",
           srcs=(VGPR, CONSTANT, CONSTANT, CONSTANT, CONSTANT),
           format="siowrrot_imm")
machine_op("siowrrot_imm_c4",
           srcs=(VGPR, VGPR, VGPR, VGPR, CONSTANT, CONSTANT, CONSTANT,
                 CONSTANT),
           format="siowrrot_imm_c4")
machine_op("sioexport", srcs=(CONSTANT, CONSTANT), format="sioexport")
# Geometry stage: SIO0 ring read returning four consecutive channels.
machine_op("siordrot_id_c4",
           
           
           format="siordrot_id_c4",
           def_group_size=4, def_group_alignment=4)
# Geometry stage: one 32-bit SIO1 output slot (data, selector, channum,
# offset, slot).
machine_op("siowrrot",
           srcs=(VGPR, CONSTANT, CONSTANT, CONSTANT, CONSTANT),
           format="siowrrot")
# Geometry emit with primitive cut (2) and without (3).  The VJ field is an
# inline chunk constant for the ordinary open path, or a VGPR selector for
# the recovered multi-varying stream templates.
machine_op("v_emit2", srcs=(VGPR, SGPR, VGPR | CONSTANT), format="v_emit2")
machine_op("v_emit3", srcs=(VGPR, SGPR, VGPR | CONSTANT), format="v_emit3")


# Early mask allocation may give a value an SGPR home before it is spilled.
# These classes select those early restores. Final physical preservation uses
# memory effects and includes late spill code and unresolved access classes.
LANE_MASK_CLOBBER_NAMES = ("NONE", "BUFFER", "SAMPLER", "FLAT", "ATOMIC")


def _lane_mask_clobber(name):
    # LG200: no memory access writes a mask register.
    #
    # [HW] 2026-11-28, LG200 CPIPE, 32 lanes: a wave installed four distinct
    # patterns in p0..p3, ran one access and read all four back unchanged, for
    # buffer loads (b32, b128), buffer stores, the scalar flat load, shared
    # loads and stores, the out-of-bounds forms, and the buffer and shared
    # atomics (both shown to have modified memory).  A deliberate
    # s_mov_b32 p0, 0 in the same program was visible, so the readback sees a
    # write.  The opcode table therefore has no class to select: a mask is
    # written only by an instruction that names one.
    return 0  # NONE


for _opcode in OPCODES:
    _opcode.lane_mask_clobber = _lane_mask_clobber(_opcode.machine or _opcode.name)

# The SSA-destruction set: every p_parallelcopyN form, the scalar SGPR copies
# included, but not p_copy.  is_parallel_copy is the narrower RA/validator
# attribute (VGPR group copies only), so SSA elimination gets its own generated
# predicate instead of listing P_PARALLELCOPY_S4/S2 explicitly.
for _opcode in OPCODES:
    _opcode.is_ssa_parallel_copy = _opcode.name.startswith("p_parallelcopy")


# ---------------------------------------------------------------------------
# Group and tuple geometry, declared once (WP-21: RA-006, ENC-009, TEXGS-003).
#
# "How many consecutive registers does this value take" used to be answered in
# four places: the convex allocator's wide_pairs (a format list that had
# drifted two formats behind the ISA), the sampler packer's per-format window
# (the same range written out again in each case), the texture-coordinate
# materializer (a ladder of copy widths) and the alias table.  A value's
# geometry is a property of the opcode, so it is derived here and the
# consumers read the generated fields:
#
#   has_wide_value            the opcode carries a 64-bit value in a VGPR pair
#   src_tuple_sizes           bit w set when a w-register source tuple is
#                             encodable for this opcode's format
#   p_parallelcopy_for_width  the pseudo that materializes a w-wide tuple
#                             (generated function, see lco_opcodes_c.py)
# ---------------------------------------------------------------------------

# The sampler families' source-tuple windows.  The window is a property of the
# encoding, not of the packer: samp covers the 3-5 coordinate/bias/offset
# window plus the eight-slot samp_c_d_o shadow-gradient-with-offset carrier,
# samp_d the 4-10 gradient and offset tuples, samp_l the 3-5 compare/layer
# forms.  Formats that are not listed take any consecutive run (gather, whose
# encoding does not fix the window).
SRC_TUPLE_WINDOWS = {
    "samp": (3, 4, 5, 8),
    "samp_b": (3, 4, 5, 8),
    "samp_c": (3, 4, 5, 8),
    "samp_l": (3, 4, 5),
    "samp_d": (4, 5, 6, 7, 8, 9, 10),
}

# The 64-bit value families: the format is the ISA's own statement that the
# operand pair is one value.  vop2_wide_compare and vop1_wide_src belong here
# even though they carry the pair on the source side only - they are the two
# the convex allocator's hand-written list was missing (RA-006), which left a
# 64-bit compare's second half without a live range.
# How many consecutive-register pair windows a wide format carries.  The count
# belongs to the format, not to the opcode: one for the vop1_wide family and
# the mixed vop2_wide_mixed, two for vop2_wide and vop2_wide_compare, three for
# vop3_wide.  vop1_wide_dst carries its pair on the destination side, where the
# allocator's source-pair loop has nothing to tie (the destination pair is the
# def group's job), so the count is validated against the side the format uses.
# The allocator used to keep its own copy of this table and that copy had
# fallen two formats behind the ISA (RA-006).
WIDE_PAIR_COUNTS = {
    "vop1_wide_dst": 1,
    "vop1_wide_src": 1,
    "vop1_wide": 1,
    "vop2_wide_mixed": 1,
    "vop2_wide": 2,
    "vop2_wide_compare": 2,
    "vop3_wide": 3,
}

WIDE_VALUE_FORMATS = frozenset(WIDE_PAIR_COUNTS)

for _opcode in OPCODES:
    _opcode.has_wide_value = _opcode.format in WIDE_VALUE_FORMATS
    _opcode.wide_pair_count = WIDE_PAIR_COUNTS.get(_opcode.format, 0)
    if _opcode.wide_pair_count:
        # A pair window that no operand pair can fill is a model error: the
        # allocator would register a group the encoding cannot address.
        _side = (len(_opcode.defs) if _opcode.format == "vop1_wide_dst"
                 else len(_opcode.srcs))
        if _opcode.wide_pair_count * 2 > _side:
            raise ValueError(
                "opcode %s declares %d wide pair window(s) but carries only "
                "%d register(s) on that side"
                % (_opcode.name, _opcode.wide_pair_count, _side))
    _window = SRC_TUPLE_WINDOWS.get(_opcode.format)
    _opcode.src_tuple_sizes = 0
    if _window is None:
        continue
    _sizes = 0
    for _width in _window:
        if _width < 2 or _width > MAX_SRCS:
            raise ValueError(
                "source tuple width %d out of range for format %s"
                % (_width, _opcode.format))
        _sizes |= 1 << _width
    _opcode.src_tuple_sizes = _sizes
    # The window is the single source, so an opcode that declares a tuple the
    # window cannot encode is a model error, not a packer error.
    if (_opcode.src_group_size and
            not (_sizes >> _opcode.src_group_size) & 1):
        raise ValueError(
            "opcode %s declares a %d-register source tuple that the %s "
            "window does not encode"
            % (_opcode.name, _opcode.src_group_size, _opcode.format))

# The parallel-copy pseudos are the tuple materializers, so their width is the
# opcode model's, not a literal in the selector.  The SGPR copies share the
# is_parallel_copy flag but are not VGPR tuples, hence the class filter.
PARALLEL_COPY_FOR_WIDTH = {}
for _opcode in OPCODES:
    if (_opcode.is_parallel_copy and _opcode.defs and
            _opcode.defs[0] == VGPR and _opcode.def_group_size >= 2):
        _previous = PARALLEL_COPY_FOR_WIDTH.get(_opcode.def_group_size)
        if _previous is not None:
            raise ValueError(
                "two parallel-copy pseudos of width %d: %s and %s"
                % (_opcode.def_group_size, _previous.name, _opcode.name))
        PARALLEL_COPY_FOR_WIDTH[_opcode.def_group_size] = _opcode

# The widest tuple any parallel copy materializes.  Arrays that hold a tuple
# while it is being built size themselves from this instead of a literal.
MAX_PARALLEL_COPY_WIDTH = max(PARALLEL_COPY_FOR_WIDTH, default=0)

# The widest definition group the model declares.  The generator exports it so
# arrays sized for a parallel copy (the SSA-destruction schedule, the
# allocator's per-instruction definition list) can be checked against the model
# instead of a hand-written bound.
MAX_DEF_GROUP_SIZE = max((opcode.def_group_size for opcode in OPCODES), default=1)


# Wait/hazard class.  A producing instruction whose result is not ready after
# one issue needs a `check` before any consumer reads that result.  The class
# says which pipe owns the wait, so the selector reads table data instead of
# reasoning about each opcode.
WAIT_CLASS_NAMES = ("NONE", "VECTOR_MEMORY", "SCALAR_MEMORY", "SIO_EMIT")


def _wait_class(name):
    if (name.startswith("load_v_") or name.startswith("store_v_") or
            name.startswith("atomic_v_") or name.startswith("samp") or
            name.startswith("gather")):
        return 1  # VECTOR_MEMORY
    if (name.startswith("load_s_") or name.startswith("store_sm") or
            name.startswith("load_sm") or name.startswith("atomic_sm")):
        return 2  # SCALAR_MEMORY
    # The shared-memory permute family is a wait producer too: the result comes
    # back through the workgroup lds path, not from a forwarding ALU pipe.  The
    # prefix rules above miss its "v_*_sm_b32" spelling, and a NONE class is not
    # neutral: its consumer must wait for the shared domain.
    if (name.startswith("v_bperm_sm") or name.startswith("v_perm_sm")):
        return 2  # SCALAR_MEMORY (shared-memory permute)
    if (name.startswith("v_emit") or name.startswith("sio")):
        return 3  # SIO_EMIT
    return 0  # NONE


for _opcode in OPCODES:
    _opcode.wait_class = _wait_class(_opcode.machine or _opcode.name)


# Costs use the compute timestamp unit. Window bounds and dependency chains
# remain distinguishable, and unlisted encoding variants have unknown cost.
def compute_scheduling_costs(opcodes, path):
    names = {op.name for op in opcodes}
    costs = {}
    with path.open() as table:
        rows = (line for line in table if not line.startswith("#"))
        for row in csv.DictReader(rows, delimiter="\t"):
            name = row["opcode"]
            if name not in names or name in costs:
                raise ValueError(f"{path}: unknown or duplicate opcode {name}")
            if row["lat_template"] not in ("dependency_chain", "window_bound"):
                raise ValueError(f"{path}: {name}: unknown latency template")
            measured_latency = row.get("lat_ticks")
            measured_throughput = row.get("tp_ticks")
            if measured_latency:
                ticks = round(float(measured_latency))
            else:
                latency = int(row["lat256"]) - int(row["lat64"])
                ticks = round(latency / (256 - 64))
            if measured_throughput:
                issue_ticks = round(float(measured_throughput))
            else:
                throughput = int(row["tp256"]) - int(row["tp64"])
                issue_ticks = round(throughput / (256 - 64))
            if not (1 <= ticks <= 255 and 1 <= issue_ticks <= 255):
                raise ValueError(f"{path}: {name}: invalid compute timestamp windows")
            kind = "CHAIN" if row["lat_template"] == "dependency_chain" else "WINDOW"
            costs[name] = kind, ticks, issue_ticks
    return costs


# Operand order does not matter for these.  Value numbering canonicalises
# the order with the flag, so "a + b" and "b + a" become one expression;
# the list is explicit (rather than derived from the mnemonic) because a
# name is not a contract: v_sub_f32 sorts the other way, and the shift
# forms are not commutative at all.
_COMMUTATIVE = {
    "v_add_f32", "v_add_f64", "v_add_i32", "v_add_u32",
    "v_mul_f32", "v_mul_f64", "v_mul_i32", "v_mul_u32",
    "v_min_f32", "v_max_f32",
    "v_min_i32", "v_max_i32", "v_min_u32", "v_max_u32",
    "v_min_f64", "v_max_f64",
    "v_and_b32", "v_or_b32", "v_xor_b32",
    "s_add_i32", "s_add_u32", "s_mul_i32",
    "s_and_b32", "s_or_b32", "s_xor_b32",
    "s_min_i32", "s_max_i32", "s_min_u32", "s_max_u32",
}
_unknown_commutative = _COMMUTATIVE - {op.name for op in OPCODES}
if _unknown_commutative:
    raise ValueError(
        "commutative table names unknown opcodes: "
        + ", ".join(sorted(_unknown_commutative)))
for _opcode in OPCODES:
    _opcode.commutative = _opcode.name in _COMMUTATIVE


# The memory effect belongs to the instruction set, not to the instruction.  A
# load reads, a store writes, an atomic does both.  Keeping it here means the
# wait and hazard passes do not re-derive it from the format, and a new memory
# opcode cannot be added without a decision about its effect.
for _opcode in OPCODES:
    if _opcode.format in _MEM_READ_WRITE_FORMATS:
        # A read-write format is shared by a pure read, a pure write and a
        # read-modify-write (the shared-memory family is one format), so the
        # effect follows the mnemonic where the format cannot tell.
        if _opcode.name.startswith("load_"):
            _opcode.mem_kind = 1
        elif _opcode.name.startswith("store_"):
            _opcode.mem_kind = 2
        else:
            _opcode.mem_kind = 3
    elif _opcode.format in _MEM_WRITE_FORMATS:
        _opcode.mem_kind = 2
    elif _opcode.format in _MEM_READ_FORMATS:
        _opcode.mem_kind = 1
    else:
        _opcode.mem_kind = 0
    _opcode.mem_kind_name = ("NONE", "READ", "WRITE", "READ_WRITE")[
        _opcode.mem_kind]

# Every declared memory format has to reach at least one opcode, or the table and
# the opcode list have drifted apart.
_memory_formats = _MEM_READ_FORMATS | _MEM_WRITE_FORMATS | _MEM_READ_WRITE_FORMATS
_unused = _memory_formats - {op.format for op in OPCODES if op.mem_kind != 0}
if _unused:
    raise ValueError(
        "memory formats with no opcode: " + ", ".join(sorted(_unused)))

# Which memory the effect lands in.  A load is only the same value as an
# earlier one while nothing has written *that space*: a shared-memory store
# cannot change what a buffer load read, and nothing a shader can issue changes
# what a texture fetch read.  The space is a property of the format, so a new
# memory format has to be placed before it can be added.
_MEM_SPACES = {
    # On-chip: the sm_* families address the shared (LDS) array directly.
    "LDS": {"load_sm_interp", "sm_perm", "sm_mem", "sm_atomic",
            "sm_atomic_cmpswap"},
    # The texture pipe: reads only, and they carry the side effect the sampler
    # evaluates for an implicit LOD, so a fold must not reach across them.
    "TEXTURE": {"load_v_tex_mip", "gather", "samp", "samp_b", "samp_c",
                "samp_d", "samp_l"},
}
_MEM_SPACE_NAMES = ("NONE", "GLOBAL", "LDS", "TEXTURE")
for _format in _MEM_SPACES.values():
    _unknown = _format - _memory_formats
    if _unknown:
        raise ValueError(
            "memory space names non-memory formats: " + ", ".join(sorted(_unknown)))
_space_of = {}
for _name, _formats in _MEM_SPACES.items():
    for _format in _formats:
        if _format in _space_of:
            raise ValueError(_format + " is in two memory spaces")
        _space_of[_format] = _name
for _opcode in OPCODES:
    if _opcode.mem_kind == 0:
        _opcode.mem_space = 0
    elif _opcode.format in _space_of:
        _opcode.mem_space = _MEM_SPACE_NAMES.index(_space_of[_opcode.format])
    else:
        # Everything else addresses device memory: flat, buffer, atomic.
        _opcode.mem_space = _MEM_SPACE_NAMES.index("GLOBAL")
    _opcode.mem_space_name = _MEM_SPACE_NAMES[_opcode.mem_space]

# A flat address can reach the shared aperture. Include LDS in the
# may-alias set for reads as well as writes through a generic pointer.
for _opcode in OPCODES:
    _opcode.aliases_shared = _opcode.mem_kind != 0 and "flat" in _opcode.format

# Non-memory resources accessed by the instruction stream. Memory, branches
# and SSA edges already have their own descriptions.
STREAM_EFFECTS = {
    "SYNC": ("check", "barrier"),
    "ISSUE": ("nop", "prefix_tp4"),
    "INTERPOLATION": ("v_interp_1_f32", "v_interp_2_f32", "v_interp_mov_b32"),
    "STAGE_IO": ("siordrot_id_c4", "siowrrot_imm", "siowrrot_imm_c4",
                 "siowrrot", "sioexport", "v_emit2", "v_emit3"),
}
_stream_effect = {op: effect for effect, names in STREAM_EFFECTS.items() for op in names}
for _opcode in OPCODES:
    _opcode.stream_effect = _stream_effect.get(_opcode.name, "NONE")
    if not (_opcode.defs or _opcode.mem_kind or _opcode.terminator or
            _opcode.name in _stream_effect or _opcode.name == "p_phi_gate"):
        raise ValueError(f"{_opcode.name} defines no value and declares no external effect")

_compute_costs = compute_scheduling_costs(OPCODES, Path(__file__).with_name("lg200-compute-costs.tsv"))
for _opcode in OPCODES:
    _opcode.cost_kind, _opcode.latency_ticks, _opcode.issue_ticks = (
        _compute_costs.get(_opcode.name, ("UNKNOWN", 0, 0)))
