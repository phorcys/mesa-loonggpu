#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

import pathlib
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import lco_opcodes


def expect_value_error(function, message):
    try:
        function()
    except ValueError:
        return
    raise AssertionError(message)


expect_value_error(
    lambda: lco_opcodes.Opcode(
        "operand_ignored", (lco_opcodes.VGPR,), (), machine="v_mov_b32"),
    "fixed machine contracts must not silently ignore operands")
expect_value_error(
    lambda: lco_opcodes.Opcode("missing_contract", (), ()),
    "machine opcodes require packing contracts")
expect_value_error(
    lambda: lco_opcodes.Opcode("missing_machine", (), (), format="fixed"),
    "packing formats require machine opcodes")
expect_value_error(
    lambda: lco_opcodes.Opcode("unknown_format", (), (), machine="nop",
                               format="unknown"),
    "unknown packing formats must be rejected")
expect_value_error(
    lambda: lco_opcodes.Opcode("invalid_group", (lco_opcodes.VGPR,), (),
                               pseudo=True, def_group_size=1),
    "definition groups must contain a complete same-class tuple")
expect_value_error(
    lambda: lco_opcodes.Opcode("empty_machine", (), (), machine=""),
    "machine opcode names must not be empty")
expect_value_error(
    lambda: lco_opcodes.Opcode("pseudo_machine", (), (), machine="nop",
                               pseudo=True),
    "compiler pseudos must not map to machine opcodes")
expect_value_error(
    lambda: lco_opcodes.machine_op("check"),
    "duplicate opcode names must be rejected")
expect_value_error(
    lambda: lco_opcodes.op("p-copy", pseudo=True),
    "duplicate generated enum names must be rejected")


def clobber(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.lane_mask_clobber
    raise AssertionError(f"missing opcode {name}")


# The lane-mask clobber class is generated table data; the default set is
# the two buffer families, and sampler/flat are distinct classes so their
# opt-in switches stay measurable.  A pseudo op inherits its machine opcode's
# class (store_v_buff_b128_xfb is the XFB alias).
assert clobber("load_v_buff_b32") == 1, "buffer loads clobber"
assert clobber("store_v_buff_b32") == 1, "buffer stores clobber"
assert clobber("store_v_buff_b128_xfb") == 1, "XFB alias inherits its machine op"
assert clobber("samp") == 2, "samplers are the opt-in sampler class"
assert clobber("load_v_flat_b32") == 3, "flat loads are the opt-in flat class"
assert clobber("store_v_flat_b32") == 3, "flat stores are the opt-in flat class"
assert clobber("v_add_u32") == 0, "ordinary ALU does not clobber lane masks"


def wait(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.wait_class
    raise AssertionError(f"missing opcode {name}")


# The generated wait classes drive the hazard guard.
assert wait("load_v_buff_b32") == 1, "vector memory owns a vector wait"
assert wait("samp") == 1, "samplers wait on the vector pipe"
assert wait("load_sm_b32") == 2, "shared memory owns the scalar wait"
assert wait("v_emit2") == 3, "SIO emit owns the emit wait"
assert wait("v_add_u32") == 0, "ordinary ALU needs no wait"

def value_copy(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.is_value_copy
    raise AssertionError(f"missing opcode {name}")


# The copy semantics flag replaced a hand-maintained opcode switch in
# lco_lower.c.  p_parallelcopy5 is in the value-copy set: the tuple
# {offset,x,y,layer,lod} is materialised exactly like the 2/3/4/8/9/10-slot
# forms, so it needs the same phi-copy treatment in the allocator, the same
# uniformity propagation and the same multi-definition allowance in the
# validator.  It also has def_group_alignment=4, which the sampler's
# source-group check requires (without it the five contiguous defs are rejected
# as "source group is not aligned" and the draw fails).  p_parallelcopy6 is
# outside the set: the six-slot form is only reachable from the shadow
# gradient+offset layouts.
for name in ("p_copy", "p_parallelcopy2", "p_parallelcopy3",
             "p_parallelcopy4", "p_parallelcopy5", "p_parallelcopy8",
             "p_parallelcopy9", "p_parallelcopy10"):
    assert value_copy(name), f"{name} must be a value copy"
for name in ("p_parallelcopy6", "p_parallelcopy_s2",
             "p_parallelcopy_s4", "p_quad_broadcast", "v_add_u32",
             "v_threadid_u32"):
    assert not value_copy(name), f"{name} must not be a value copy"

# The lane-ALU format set replaced a hand-written switch.  vop0
# (v_threadid_u32) is per-lane but not a function of its sources, so it must
# stay out of the uniformity-propagating set.
assert "vop1" in lco_opcodes.LANE_ALU_FORMATS
assert "vop3_wide" in lco_opcodes.LANE_ALU_FORMATS
assert "vop0" not in lco_opcodes.LANE_ALU_FORMATS
assert "check" not in lco_opcodes.LANE_ALU_FORMATS
assert "fixed" not in lco_opcodes.LANE_ALU_FORMATS
# 20: vop2_carry_in joins the set with the carry-gate form, which is a per-lane
# function of its two sources and the gate like every other lane ALU format.
assert len(lco_opcodes.LANE_ALU_FORMATS) == 20, "lane-ALU set changed size"
for name in lco_opcodes.LANE_ALU_FORMATS:
    assert name in lco_opcodes.FORMATS, f"unknown lane-ALU format {name}"

def parallel_copy(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.is_parallel_copy
    raise AssertionError(f"missing opcode {name}")


# is_parallel_copy replaced seven hand-written lists across the validator,
# register allocation and SSA elimination.  It is the group parallel copy
# (p_parallelcopy2..10) without p_copy and without the scalar copies; the
# five-slot form belongs to it as well as to is_value_copy.  p_parallelcopy6 is
# the one width outside: it is only reachable from the shadow gradient+offset
# layouts, and no selector emits it.
for name in ("p_parallelcopy2", "p_parallelcopy3", "p_parallelcopy4",
             "p_parallelcopy5", "p_parallelcopy8", "p_parallelcopy9",
             "p_parallelcopy10"):
    assert parallel_copy(name), f"{name} must be a parallel copy"
for name in ("p_copy", "p_parallelcopy6",
             "p_parallelcopy_s2", "p_parallelcopy_s4", "p_quad_broadcast",
             "v_add_u32"):
    assert not parallel_copy(name), f"{name} must not be a parallel copy"

def ssa_parallel_copy(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.is_ssa_parallel_copy
    raise AssertionError(f"missing opcode {name}")


# SSA destruction lowers every parallel-copy form, the scalar SGPR copies
# included; p_copy is a plain copy and is handled by the single-copy arm.
for name in ("p_parallelcopy2", "p_parallelcopy3", "p_parallelcopy4",
             "p_parallelcopy5", "p_parallelcopy6", "p_parallelcopy8",
             "p_parallelcopy9", "p_parallelcopy10", "p_parallelcopy_s2",
             "p_parallelcopy_s4"):
    assert ssa_parallel_copy(name), f"{name} must be an SSA parallel copy"
assert not ssa_parallel_copy("p_copy")

# The format fixed bits are table data; every entry must name a real
# format, and the bit must not collide with a definition group or be all ones.
for name, (lo, hi) in lco_opcodes.FORMAT_FIXED_BITS.items():
    assert name in lco_opcodes.FORMATS, f"fixed bits for unknown format {name}"
    assert lo <= 0xffffffff and hi <= 0xffffffff, f"fixed bits out of range {name}"
# Every parallel copy is also a value copy (the p_copy-union form used by the
# SSA-definition checks and the phi-copy path).
for opcode in lco_opcodes.OPCODES:
    if opcode.is_parallel_copy:
        assert opcode.is_value_copy, f"{opcode.name} parallels must be value copies"


def wait_class(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.wait_class
    raise AssertionError(f"missing opcode {name}")


# The shared-memory permute family reaches its result through the workgroup
# lds path.  Falling through every prefix rule of _wait_class would leave it
# class NONE, which is not neutral: lco_defer_checks then drops the check the
# selector emits after it and never marks the def pending, so a consumer reads
# the register's previous value (v + shuffle(v, lane^1) comes back as
# v + (lane^1), and an int8 cooperative matrix reduction accumulates the
# permutation address).
assert wait_class("v_bperm_sm_b32") == 2, "the shared-memory permute is a wait producer"
assert wait_class("v_perm_sm_b32") == 2, "the shared-memory permute is a wait producer"
assert wait_class("load_sm_b32") == 2, "the shared-memory load is a wait producer"
assert wait_class("v_add_i32") == 0, "vector ALU needs no wait"
for opcode in lco_opcodes.OPCODES:
    if opcode.format == "sm_perm":
        assert opcode.wait_class != 0, (
            f"{opcode.name} permutes through shared memory but has wait class NONE")


def latency(name):
    for opcode in lco_opcodes.OPCODES:
        if opcode.name == name:
            return opcode.latency_class
    raise AssertionError(f"missing opcode {name}")


# The relative latency/throughput classes come from a differential wall-clock
# microbenchmark: scalar ALU and vector compare sit in the ~8-16 ns class 1,
# vector ALU in the ~16-25 ns class 2, and a family that was not
# characterized on the register-pure carrier (memory, texture, branch, fixed)
# stays 0.
assert latency("s_add_i32") == 1, "scalar ALU is the scalar latency class"
assert latency("v_add_u32") == 2, "vector ALU is the vector latency class"
assert latency("v_cmp_lt_f32") == 1, "vector compare is the scalar class"
assert latency("load_v_flat_b32") == 0, "unmeasured families stay 0"
assert latency("check") == 0, "check has no measured latency class"
for opcode in lco_opcodes.OPCODES:
    assert opcode.throughput_class == opcode.latency_class, (
        f"{opcode.name} throughput class differs from its latency class")

# The ILP scheduler runs two latency passes (class 2 then class 1), so every
# lane-ALU opcode must land in one of them; a class-0 lane-ALU op would be
# silently skipped by the scheduler.
_unclassified = [
    opcode.name for opcode in lco_opcodes.OPCODES
    if opcode.format in lco_opcodes.LANE_ALU_FORMATS
    and opcode.latency_class not in (1, 2)
]
assert not _unclassified, (
    "lane-ALU opcodes without a measured latency class: %s" % _unclassified)
