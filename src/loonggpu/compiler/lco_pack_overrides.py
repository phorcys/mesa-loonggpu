# SPDX-License-Identifier: MIT
"""Check LCO operand contracts and legacy overrides against LG200 machine rows."""
import csv
from pathlib import Path
import re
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


# The lane-ALU packer names its operands positionally in a table that repeats
# what each machine row already states in its layout.  Nothing compares the
# two, so a transposed pair would pack, pass the packed-bits check and pass the
# fuzz.  Derive the expected order from the rows and require the table to
# agree - the check lives here rather than in C because the rows do.
_FIELD_ENTRY = re.compile(
    r"\{\s*LG200_FIELD_(\w+),\s*LCO_PACK_OP_\w+,\s*(\d+),\s*(true|false),")
_TABLE_HEAD = re.compile(
    r"static const struct lco_pack_field_spec (\w+)\[\] = \{")
_FORMAT_TABLES = {
    "vop2": "vop2_fields",
    "vop2_dp4a": "vop2_fields",
    "vop2_carry": "vop2_carry_fields",
    "vop2_carry_in": "vop2_carry_in_fields",
    "vop2_compare": "vop2_compare_fields",
}


def _read_lane_alu_tables(path):
    tables, current = {}, None
    for line in path.read_text().splitlines():
        head = _TABLE_HEAD.search(line)
        if head:
            current = head.group(1)
            tables[current] = []
            continue
        if current is None:
            continue
        if line.strip() == "};":
            current = None
            continue
        entry = _FIELD_ENTRY.search(line)
        if entry:
            tables[current].append(
                (entry.group(1), int(entry.group(2)), entry.group(3) == "true"))
    if not tables:
        raise ValueError(f"{path}: no field tables found; the parse must not pass silently")
    return tables


def validate_lane_alu_fields(compiler_dir, opcodes, rows):
    """Require every format's operand table to match the row's own order."""
    tables = _read_lane_alu_tables(compiler_dir / "lco_pack_lane_alu.c")
    checked = 0
    for name, op in ((op.machine, op) for op in opcodes):
        table = _FORMAT_TABLES.get(op.format)
        if table is None:
            continue
        row = rows.get(name)
        if row is None:
            raise ValueError(f"{op.name}: machine row {name} is missing")
        if table not in tables:
            raise ValueError(f"{op.name}: field table {table} is not in the packer")
        layout = [part.partition("@")[0].partition("x")[0]
                  for part in row["layout"].split(";") if part]
        entries = tables[table]
        known = {field for field, _, _ in entries}
        unknown = known - set(layout)
        if unknown:
            raise ValueError(
                f"{op.name}: {table} names {sorted(unknown)} that the row does not carry")
        # A source's slot must follow the order its field appears in the row.
        sources = [(field, slot) for field, slot, is_def in entries if not is_def]
        by_field = {field: slot for field, slot in sources}
        positions = [layout.index(field) for field in by_field]
        if positions != sorted(positions):
            raise ValueError(
                f"{op.name}: {table} transposes its sources: "
                f"{sorted(by_field.items(), key=lambda kv: kv[1])} against row order {layout}")
        defs = [slot for _, slot, is_def in entries if is_def]
        if defs != list(range(len(defs))):
            raise ValueError(f"{op.name}: {table} numbers its definitions {defs}")
        checked += 1
    if not checked:
        raise ValueError("lane-ALU field tables matched no opcode")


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
    validate_lane_alu_fields(here, [op for op in opcodes if not op.pseudo], rows)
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
