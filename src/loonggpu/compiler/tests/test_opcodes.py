#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT

from copy import copy
import csv

import pathlib
import tempfile
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import lco_opcodes
from lco_pack_overrides import read_overrides


def expect_value_error(function, message):
    try:
        function()
    except ValueError:
        return
    raise AssertionError(message)


# Reject any declared operand that the packer cannot represent.
assert not lco_opcodes.SIGNATURE_MISMATCHES, lco_opcodes.SIGNATURE_MISMATCHES

# The mip form writes M.un1 through its named operand at pack time. A stale
# format override must not be able to write that parameter as a reserved bit.
with tempfile.TemporaryDirectory() as directory:
    table = pathlib.Path(directory) / "overrides.tsv"
    table.write_text("mnemonic\tformat\tignored_lo\tignored_hi\treserved_lo\treserved_hi\n"
                     "load_v_tex_mip\tload_v_tex_mip\t0\t0\t0\t400\n")
    expect_value_error(lambda: read_overrides(lco_opcodes.OPCODES, table),
                       "a packing override cannot overwrite an active coordinate modifier")

    # The LCO load carrier has a single legacy reserved bit. The VQ byte
    # and its offset are active operands in the pinned load_v_buff_b32 row.
    header = table.read_text().splitlines()[0]
    def load_override(ignored_lo, reserved_hi):
        table.write_text(header + "\n" + "load_v_buff_b32\tload_v_buff\t" +
                         f"{ignored_lo:x}\t0\t0\t{reserved_hi:x}\n")
        return read_overrides(lco_opcodes.OPCODES, table)

    assert load_override(0, 1 << 27) == {("load_v_buff_b32", "load_v_buff"): (0, 1 << 27)}
    expect_value_error(lambda: load_override(1 << 16, 1 << 27),
                       "the VQ8 operand cannot become an ignored-bit override")
    expect_value_error(lambda: load_override(0, (1 << 27) | 1),
                       "the UO12 offset cannot become a reserved-bit override")

# Keep the machine identity and fixed bits intact. A register role or tuple
# width error must still name the affected LCO variant during generation.
for name, field, wrong in (
        ("store_v_buff_b128_xfb", "src_group_size", 0),
        ("load_v_buff_b64", "defs", (lco_opcodes.VGPR,)),
        ("load_v_buff_b32", "srcs", (lco_opcodes.SGPR, lco_opcodes.VGPR, lco_opcodes.CONSTANT)),
        ("v_absdiff_u32", "defs", (lco_opcodes.VGPR,)),
        ("v_addc_u32", "format", "vop2_carry")):
    variants = [copy(op) if op.name == name else op for op in lco_opcodes.OPCODES]
    changed, = [op for op in variants if op.name == name]
    setattr(changed, field, wrong)
    try:
        read_overrides(variants)
    except ValueError as error:
        assert name in str(error), str(error)
    else:
        raise AssertionError(f"{name}: incorrect {field} passed machine-row validation")

# Freeze the scope independently of the current generator. The old non-memory
# effect count included control flow and external operations as well as SOPs.
with pathlib.Path(__file__).with_name("m0-scalar-effects.tsv").open() as f:
    rows = {r["opcode"]: r for r in csv.DictReader(
        (line for line in f if not line.startswith("#")), delimiter="\t")}
def observable(op):
    return bool(op.mem_kind or op.terminator or op.is_phi or op.stream_effect != "NONE")


inventory = {op.name: op for op in lco_opcodes.OPCODES if
             (op.format or "").startswith("sop") or (not op.mem_kind and observable(op))}
assert rows.keys() == inventory.keys()
for name, op in inventory.items():
    role = rows[name]["role"]
    assert observable(op) == (role == "observable"), name
    if role != "observable":
        assert op.can_eliminate == (role == "scalar"), name
