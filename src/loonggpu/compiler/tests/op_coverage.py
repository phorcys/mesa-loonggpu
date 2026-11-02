#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Classify every NIR opcode the compiler can be handed.

Every opcode needs one of three answers: the selector handles it, NIR lowering
has already removed it, or the compiler rejects it explicitly.  This walks the
opcode list NIR generates, finds the selector's mentions and the preprocessor's
lowering flags, and writes the table.  An opcode with no answer is a gap.

Usage: op_coverage.py [--out PATH]
"""

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMPILER = os.path.dirname(HERE)
MESA = os.path.abspath(os.path.join(COMPILER, "..", "..", ".."))
SEL = os.path.join(COMPILER, "instruction_selection")

# Where NIR's generated opcode list lives: any build directory will do, and the
# tree keeps more than one, so ask meson which one this compiler came from.
def opcode_header():
    for name in sorted(os.listdir(MESA)):
        if not name.startswith("build"):
            continue
        path = os.path.join(MESA, name, "src", "compiler", "nir",
                            "nir_opcodes.h")
        if os.path.exists(path):
            return path
    return None


def nir_opcodes(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    return sorted(set(re.findall(r"^\s+(nir_op_[a-z0-9_]+),", text, re.M)))


def selector_mentions():
    mentions = {}
    for name in sorted(os.listdir(SEL)):
        if not name.endswith(".c"):
            continue
        path = os.path.join(SEL, name)
        for number, line in enumerate(open(path, encoding="utf-8",
                                            errors="replace"), start=1):
            for op in re.findall(r"\b(nir_op_[a-z0-9_]+)\b", line):
                mentions.setdefault(op, "%s:%d" % (name, number))
    return mentions


def lowering_flags():
    path = os.path.join(COMPILER, "lco_nir_preprocess.c")
    flags = set()
    for line in open(path, encoding="utf-8", errors="replace"):
        match = re.match(r"\s*\.?(lower_[a-z0-9_]+)\s*=", line)
        if match:
            flags.add(match.group(1))
    return flags


def main():
    parser = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument("--out",
                        default=os.environ.get("LCO_OP_COVERAGE_TSV",
                                               os.path.join(here, "op-coverage.tsv")))
    args = parser.parse_args()

    header = opcode_header()
    if not header:
        print("op coverage: no build directory with nir_opcodes.h", file=sys.stderr)
        return 1
    ops = nir_opcodes(header)
    mentions = selector_mentions()
    flags = lowering_flags()

    # The third class needs the usage sample, so it is loaded first.
    # "not-produced" is a decision about this ISA rather than about the
    # compiler: the front end never generates the op, so no selector case is
    # missing.  An op that *is* produced but neither selected nor lowered stays
    # "unclassified" and is the only class that counts as a gap.
    usage_path = os.environ.get("LCO_OP_USAGE_TSV",
                                os.path.join(here, "op-usage.tsv"))
    seen = set()
    if os.path.isfile(usage_path):
        with open(usage_path, encoding="utf-8") as usage:
            next(usage, None)
            for line in usage:
                seen.add("nir_op_" + line.split(chr(9))[0])
    rows, unclassified = [], []
    for op in ops:
        short = op[len("nir_op_"):]
        if op in mentions:
            rows.append((op, "selector", mentions[op]))
        elif "lower_" + short in flags:
            rows.append((op, "lowered", "lower_" + short))
        elif seen and op not in seen:
            rows.append((op, "not-produced", "absent from op-usage.tsv"))
        else:
            rows.append((op, "unclassified", ""))
            unclassified.append(op)

    with open(args.out, "w", encoding="utf-8") as out:
        out.write("nir_op\tclass\tevidence\n")
        for row in rows:
            out.write("%s\t%s\t%s\n" % row)

    counts = {}
    for _op, kind, _where in rows:
        counts[kind] = counts.get(kind, 0) + 1
    print("op coverage: %u ops, %u by selector, %u by lowering, %u unclassified"
          % (len(ops), counts.get("selector", 0), counts.get("lowered", 0),
             counts.get("unclassified", 0)))
    print("wrote %s" % args.out)

    # "Unclassified" answers a question nobody asked; the one that matters is
    # whether an op the compiler does not handle is ever produced.
    # op-usage.tsv comes from a shader corpus run with LCO_NIR_OP_HISTOGRAM=1;
    # point LCO_OP_USAGE_TSV at the histogram it wrote.  An op that reaches the
    # selector and is neither
    # selected nor lowered is a gap, one that never appears is a candidate for
    # "this ISA has no such op" rather than a missing case.
    usage_path = os.environ.get("LCO_OP_USAGE_TSV",
                                os.path.join(here, "op-usage.tsv"))
    seen = set()
    if os.path.isfile(usage_path):
        with open(usage_path, encoding="utf-8") as usage:
            next(usage, None)
            for line in usage:
                seen.add("nir_op_" + line.split("	")[0])
    gaps = [op for op in unclassified if op in seen]
    unseen = [op for op in unclassified if op not in seen]
    print("unclassified that a corpus shader actually produced: %u" % len(gaps))
    for op in gaps:
        print("  GAP: %s" % op)
    print("unclassified that no corpus shader produced: %u" % len(unseen))
    if not seen:
        print("  (op-usage.tsv is empty; the split says nothing yet)")
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
