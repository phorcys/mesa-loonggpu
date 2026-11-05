#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Pin the LG200 codec projection from the instruction registry."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess

from gen_lg200_isa import parse_layout
from gen_lg200_xml import ENCODING_FIELDS, OPERAND_FIELDS

FAMILIES = ("atomic", "control-prefix", "interpolation", "memory-image",
            "scalar-alu", "sio-export", "vector-alu")
COLUMNS = ["generation", "mnemonic", "assembly_name", "syntax", "inactive_layout", "format_id",
           *(name for name, _ in ENCODING_FIELDS + OPERAND_FIELDS)]


def project_row(source_row, formats):
    name = source_row["mnemonic"]
    format_name = source_row["format"]
    if source_row["generation"] != "lg200" or format_name not in formats:
        raise ValueError(f"{name}: unsupported generation or format")
    if source_row["format_id"] != formats[format_name]["id"]:
        raise ValueError(f"{name}: format ID disagrees with the format table")

    parameters = {
        "lo": int(source_row["parameter_mask_lo"], 16),
        "hi": int(source_row["parameter_mask_hi"], 16),
    }
    fields = []
    inactive = []
    parameter_union = {"lo": 0, "hi": 0}
    for spec in source_row["operand_layout"].split(";") if source_row["operand_layout"] != "-" else []:
        field_name, separator, ranges = spec.partition("@")
        if not separator:
            raise ValueError(f"{name}: malformed operand layout {spec}")
        parsed = parse_layout(spec)
        masks = {"lo": 0, "hi": 0}
        for part in parsed[0]["ranges"]:
            half = part["half"][-2:]
            masks[half] |= ((1 << part["width"]) - 1) << part["low"]
        overlaps = {half: masks[half] & parameters[half] for half in ("lo", "hi")}
        if any(overlaps[half] not in (0, masks[half]) for half in ("lo", "hi")):
            raise ValueError(f"{name}: {field_name} partly overlaps the parameter mask")
        if any(overlaps.values()):
            fields.append(spec)
            for half in ("lo", "hi"):
                parameter_union[half] |= masks[half]
        else:
            inactive.append(spec)
    if parameter_union != parameters:
        raise ValueError(f"{name}: active operands differ from the parameter mask")

    row = {"generation": "lg200", "mnemonic": name.replace(".", "_"), "assembly_name": name,
           "syntax": source_row["syntax"], "inactive_layout": ";".join(inactive) or "-", "format_id": source_row["format_id"]}
    row["operand_signature"] = "".join(spec.partition("@")[0] for spec in fields) or "-"
    row["operand_layout"] = ";".join(fields) or "-"

    for column, _ in ENCODING_FIELDS:
        if column.startswith("reserved_mask_"):
            half = column[-2:]
            bits = int(source_row[column], 16) & ~int(source_row[f"fixed_mask_{half}"], 16)
            row[column] = f"{bits:08x}"
        else:
            row[column] = source_row[column]
    return row


def snapshot(source, requested_revision):
    revision = subprocess.check_output(
        ["git", "-C", source, "rev-parse", "--verify",
         f"{requested_revision}^{{commit}}"], text=True).strip()
    source_hashes = {}

    def committed(path):
        data = subprocess.check_output(["git", "-C", source, "show", f"{revision}:{path}"])
        if (source / path).read_bytes() != data:
            raise ValueError(f"{path}: instruction documentation differs from {revision}")
        source_hashes[path] = hashlib.sha256(data).hexdigest()
        return data

    encoding = committed("docs/gpu/isa/encoding.md").decode()
    committed("docs/gpu/isa/reference.md")
    committed("docs/gpu/isa/operands.md")
    committed("docs/gpu/isa/families/vector.md")
    registry = list(csv.DictReader(
        io.StringIO(committed("code/lg200-instructions.tsv").decode()), delimiter="\t"))
    formats = {}
    for ident, name, high, low, width, count in re.findall(
            r'^\| (\d+) \| `([\w-]+)` \| `INST_HI\[(\d+):(\d+)\]` \| (\d+) \| (\d+) \|',
            encoding, re.MULTILINE):
        if int(ident) != len(formats) or int(high) - int(low) + 1 != int(width):
            raise ValueError(f"{name}: unexpected format table")
        formats[name] = {"id": ident, "name": name, "opcode-low": low, "opcode-high": high,
                         "rows": int(count)}
    if not formats:
        raise ValueError("missing machine formats")
    expected_names = set()
    for family in FAMILIES:
        index = committed(f"docs/gpu/instructions/{family}.md").decode()
        expected = re.findall(r"\{\{ lg200\('([\w.]+)'\) \}\}", index)
        if not expected:
            raise ValueError(f"{family}: family index has no LG200 rows")
        if len(set(expected)) != len(expected) or expected_names.intersection(expected):
            raise ValueError(f"{family}: duplicate instruction in family indexes")
        expected_names.update(expected)
    if len(registry) != len(expected_names):
        raise ValueError("instruction registry and family indexes have different row counts")
    rows = {}
    for source_row in registry:
        name = source_row["mnemonic"]
        identifier = name.replace(".", "_")
        if name not in expected_names or identifier in rows:
            raise ValueError(f"{name}: unexpected or duplicate instruction registry row")
        rows[identifier] = project_row(source_row, formats)
    if {row["assembly_name"] for row in rows.values()} != expected_names:
        raise ValueError("instruction registry differs from the family indexes")
    seed_assembly_overrides = {
        "s_cmp_imm": next(row["seed_assembly"] for row in registry
                          if row["mnemonic"].replace(".", "_") == "s_cmp_imm"),
    }
    for fmt in formats.values():
        count = sum(row["format_id"] == fmt["id"] for row in rows.values())
        if count != fmt["rows"]:
            raise ValueError(f"{fmt['name']}: found {count} rows, expected {fmt['rows']}")

    tsv = io.StringIO()
    writer = csv.DictWriter(tsv, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows[name] for name in sorted(rows))
    outputs = {"lg200-encoding.tsv": tsv.getvalue().encode(), "LICENSE": committed("LICENSE")}
    metadata = {
        "upstream": "https://github.com/jiegec/unofficial-loongarch-intrinsics-guide",
        "revision": revision,
        "source_sha256": source_hashes,
        "projection_version": 5,
        "formats": list(formats.values()),
        "columns": COLUMNS,
        "rows": len(rows),
        "seed_assembly_overrides": seed_assembly_overrides,
        "local_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in outputs.items()},
        "scope": "The committed instruction registry supplies encoding and operand rows. Operand fields outside the parameter mask are omitted from the codec; reserved bits overlapping fixed fields remain fixed.",
    }
    outputs["provenance.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD",
                        help="committed u-l-i-g revision to project (default: HEAD)")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "pinned")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    outputs = snapshot(args.source_root, args.revision)
    for name, data in outputs.items():
        path = args.output_dir / name
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif not path.exists() or path.read_bytes() != data:
            raise SystemExit(f"{path}: differs from the selected instruction documentation")


if __name__ == "__main__":
    main()
