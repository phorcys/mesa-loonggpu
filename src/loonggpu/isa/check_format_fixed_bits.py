#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check exact LCO producer overrides against the pinned instruction pages."""
import argparse
import csv
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "compiler"))
from lco_opcodes import OPCODES
from lco_pack_overrides import read_overrides


def check(family=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    overrides = read_overrides(OPCODES)
    with (HERE / "pinned/lg200-encoding.tsv").open(newline="") as handle:
        rows = {r["mnemonic"]: r for r in csv.DictReader(handle, delimiter="\t")}
    variants = {(op.machine, op.format) for op in OPCODES if op.machine}
    xml = ET.parse(HERE / "lg200.xml")
    checked = 0
    for node in xml.iter("instruction"):
        name = node.get("name")
        if family == "flat" and node.get("format") != "7":
            continue
        if family == "buffer" and "_buff" not in name:
            continue
        row = rows[name]
        enc = node.find("encoding")
        for half in ("lo", "hi"):
            for column, attribute in (("inst", "value"), ("fixed_mask", "fixed-mask"),
                                      ("opcode_mask", "opcode-mask")):
                if enc.get(f"{attribute}-inst-{half}") != row[f"{column}_{half}"]:
                    raise ValueError(f"{name}: stale {attribute} {half}")
        checked += 1
        if args.verbose:
            for key in sorted(k for k in variants if k[0] == name):
                lo, hi = overrides.get(key, (0, 0))
                print(f"{name} {key[1]} override={hi:08x}:{lo:08x}")
    if not checked:
        raise ValueError(f"no rows checked for {family}")
    print(f"Checked {checked} {family or 'LG200'} rows and {len(overrides)} producer overrides")


if __name__ == "__main__":
    check()
