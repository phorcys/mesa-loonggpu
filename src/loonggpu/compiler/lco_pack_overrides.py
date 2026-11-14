# SPDX-License-Identifier: MIT
"""Check LCO operand contracts and legacy overrides against LG200 machine rows."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isa"))
from gen_lg200_isa import parse_isa

from lco_opcodes import CONSTANT, LANE_MASK, SGPR, VGPR, VOP_SOURCE_OR_CONSTANT


def validate_operand_roles(op, row):
    """Cross-check buffer tuples and the register-form RD8 read/write roles."""
    name = op.machine
    fields = {part.partition("@")[0] for part in row["layout"].split(";")}
    if name.startswith(("load_v_buff_", "store_v_buff_")):
        load = name.startswith("load_")
        value_field = "VD8" if load else "VJ8"
        tuples = [f for f in fields if f.partition("x")[0] == value_field]
        if len(tuples) != 1:
            raise ValueError(f"{op.name}: expected one {value_field} data tuple")
        width = int(tuples[0].partition("x")[2] or 1)
        # One IR scalar names the aligned four-word descriptor. Formatted
        # multi-component loads carry an index in the historical ignored byte.
        descriptor = "RJ8x4" if load else "RK8x4"
        if descriptor not in fields or "UO12" not in fields:
            raise ValueError(f"{name}: missing {descriptor} or UO12")
        indexed = "VQ8" in fields or name.startswith("load_v_buff_fmtdesc_")
        defs = (VGPR,) * width if load else ()
        srcs = () if load else (VGPR,) * width
        if indexed or not load:
            srcs += (VGPR,)
        srcs += (SGPR, CONSTANT)
        group = op.def_group_size if load else op.src_group_size
        alignment = op.def_group_alignment if load else op.src_group_alignment
        if max(group, 1) != width or max(alignment, 1) != (width if width in (2, 4) else 1):
            raise ValueError(f"{op.name}: {value_field} tuple width {width} conflicts with "
                             f"IR group {group} alignment {alignment}")
    elif {"VD8", "RD8", "GJ11", "GK11"} <= fields and row["format"] == 4:
        # ADDC and SUBB read and update the same RD8. The other registered
        # rows with this layout expose RD8 as an additional definition.
        updates_rd8 = name in ("v_addc_u32", "v_subb_u32")
        expected_format = "vop2_carry_in" if updates_rd8 else "vop2_carry"
        if op.format != expected_format:
            raise ValueError(f"{name}: RD8 requires {expected_format}, found {op.format}")
        defs = (VGPR,) if updates_rd8 else (VGPR, SGPR | LANE_MASK)
        srcs = (VOP_SOURCE_OR_CONSTANT,) * 2 + ((SGPR | LANE_MASK,) if updates_rd8 else ())
    else:
        return
    if (op.defs, op.srcs) != (defs, srcs):
        raise ValueError(f"{op.name}: operand roles expect defs {defs} and sources {srcs}, "
                         f"found {op.defs} and {op.srcs}")


def read_overrides(opcodes, table=None, projection=None):
    here = Path(__file__).resolve().parent
    if projection is None:
        projection = here.parent / "isa/lg200.xml"
    if table is None:
        table = here / "lg200-pack-overrides.tsv"
    _, instructions, _ = parse_isa(projection)
    rows = {row["name"]: row for row in instructions}
    variants = set()
    for op in opcodes:
        if not op.pseudo:
            validate_operand_roles(op, rows[op.machine])
            variants.add((op.machine, op.format))
    overrides = {}
    with table.open(newline="") as handle:
        for rule in csv.DictReader(handle, delimiter="\t"):
            key = rule["mnemonic"], rule["format"]
            if key not in variants or key in overrides:
                raise ValueError(f"{key}: unknown or duplicate packing variant")
            row = rows[key[0]]
            bits = []
            for half in ("lo", "hi"):
                word = 0
                for category, mask in (("ignored", "print_ignored_mask"), ("reserved", "undefined_mask")):
                    value = int(rule[f"{category}_{half}"], 16)
                    allowed = row[mask][f"inst_{half}"]
                    if value & ~allowed:
                        raise ValueError(f"{key}: {half} {value:08x} outside {category} mask")
                    word |= value
                bits.append(word)
            if not any(bits):
                raise ValueError(f"{key}: empty packing override")
            overrides[key] = tuple(bits)
    return overrides
