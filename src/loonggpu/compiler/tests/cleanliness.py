#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Cleanliness metrics for the LCO compiler.

Two things grow silently while a compiler is being worked on:

  * the largest function in the tree, in lines.  A function that keeps growing
    is where the next bug will hide, and a ball of mud is not a refactor;
  * how much of the tree is duplicated.  Twelve consecutive non-trivial lines
    that appear more than once are a copy someone forgot to share.

Both are aggregate numbers against a recorded baseline, the same way the
compile metrics work: a change that wants to grow the largest function or add a
copy has to say so by editing the baseline in the same commit.

Usage:
  cleanliness.py [--compare baseline.tsv | --write baseline.tsv]
"""

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMPILER = os.path.dirname(HERE)

WINDOW = 12
# A line worth calling a duplicate: not a brace, not a lone keyword, not a
# comment.  Without this the counter measures punctuation.
TRIVIAL = re.compile(r"^[{}()\[\];,]*$|^/?\*|^/\*|^//|^#")


def sources():
    """The compiler proper, not its tests: a long test that walks a table says
    nothing about how the passes are organised, and it would hide the answer."""
    for root, dirs, files in os.walk(COMPILER):
        dirs[:] = [d for d in dirs if d != "tests"]
        for name in sorted(files):
            if name.endswith(".c"):
                yield os.path.join(root, name)


def normalized(line):
    line = line.split("/*", 1)[0].split("//", 1)[0]
    line = re.sub(r"\s+", " ", line).strip()
    return line


def functions(path):
    """Yield (name, lines) for the style this tree uses: the name starts at
    column 0, the body ends at a line that is exactly a closing brace."""
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    start = name = None
    for i, line in enumerate(lines):
        if start is None:
            match = re.match(r"([a-z_][a-z0-9_]*)\s*\(", line)
            if match:
                start, name = i, match.group(1)
            continue
        if line == "}":
            yield name, i - start + 1
            start = None


def duplicate_windows():
    """Every window of WINDOW informative lines, keyed by content, with the
    (file, informative line) sites it appears at."""
    seen = {}
    for path in sources():
        lines, where = [], []
        for number, raw in enumerate(
                open(path, encoding="utf-8", errors="replace"), start=1):
            text = normalized(raw)
            if not text or TRIVIAL.match(text):
                continue
            lines.append(text)
            where.append(number)
        name = os.path.relpath(path, COMPILER)
        for i in range(len(lines) - WINDOW + 1):
            window = "\n".join(lines[i:i + WINDOW])
            # The real line number, not the index after filtering: a report
            # that points at the wrong line is a report nobody uses.
            seen.setdefault(window, []).append((name, i, where[i]))
    return seen


def maximal_duplicates(windows):
    """Only the first window of each duplicated region.

    A copy of twenty lines shows up as eight windows, so counting windows
    reports one copy eight times.  A window starts a region when no site's
    predecessor window
    is duplicated the same number of times."""
    maximal = []
    for window, sites in windows.items():
        if len(sites) < 2:
            continue
        starts = True
        for name, index, _line in sites:
            if index == 0:
                continue
            for other_sites in windows.values():
                if len(other_sites) != len(sites):
                    continue
                if all(site[0] == n and site[1] == i - 1 for site, (n, i, _l)
                       in zip(other_sites, sites)):
                    starts = False
                    break
            if not starts:
                break
        if starts:
            maximal.append((len(sites), window, sites))
    return maximal


def duplicate_regions():
    return len(maximal_duplicates(duplicate_windows()))


def list_duplicates(limit):
    """The most repeated regions and where they are, so the number is
    actionable instead of a score."""
    ranked = sorted(maximal_duplicates(duplicate_windows()),
                    key=lambda entry: -entry[0])
    for count, window, sites in ranked[:limit]:
        first = window.splitlines()[0]
        where = " ".join("%s:%d" % (name, line) for name, _i, line in sites[:4])
        print("%ux  %-52s  %s" % (count, first[:52], where))
    print("%u duplicated regions of %d informative lines" % (len(ranked), WINDOW))


def collect():
    largest_name, largest = "", 0
    for path in sources():
        for name, length in functions(path):
            if length > largest:
                largest_name, largest = name, length
    return largest_name, largest, duplicate_regions()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", metavar="BASELINE")
    parser.add_argument("--write", metavar="BASELINE")
    parser.add_argument("--list", type=int, metavar="N",
                        help="show the N most repeated windows and exit")
    args = parser.parse_args()

    if args.list:
        list_duplicates(args.list)
        return 0

    name, largest, duplicates = collect()
    row = "largest_function\t%s\t%u\nlargest_lines\t\t%u\nduplicate_clusters\t\t%u\n" % (
        name, largest, largest, duplicates)

    if args.write:
        open(args.write, "w").write("metric\tname\tvalue\n" + row)
        print("cleanliness: wrote %s" % args.write)
        return 0

    if args.compare:
        base = {}
        for line in open(args.compare, encoding="utf-8").read().splitlines()[1:]:
            parts = line.split("\t")
            parts = [p for p in parts if p != ""]
            if len(parts) >= 2:
                base[parts[0]] = parts[1]
        limit = int(base.get("largest_lines", "0")) * 11 // 10
        if largest > limit:
            print("cleanliness: largest function grew to %u lines (%s), limit %u" %
                  (largest, name, limit))
            return 1
        if duplicates > int(base.get("duplicate_clusters", "0")):
            print("cleanliness: %u duplicated %d-line windows, baseline %s" %
                  (duplicates, WINDOW, base.get("duplicate_clusters")))
            return 1
        print("cleanliness within limits (largest %u lines in %s, %u duplicate "
              "clusters)" % (largest, name, duplicates))
        return 0

    print("largest function: %s, %u lines" % (name, largest))
    print("duplicate %d-line windows: %u" % (WINDOW, duplicates))
    return 0


if __name__ == "__main__":
    sys.exit(main())
