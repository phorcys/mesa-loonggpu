#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Per-shader compile metrics for the LCO compiler.

Code size, register peaks, the number of checks, spill and compile cost are
cheap to produce but only comparable if the corpus, the compiler and the
environment are the same every time, so they live here instead of in a shell
one-liner.

    lco_metrics.py                    print the table for the current tree
    lco_metrics.py --write PATH       rewrite a baseline table
    lco_metrics.py --compare PATH     check the tree against a baseline

--compare applies the stage-1 limits (code size +2%, checks +5%) and
refuses any growth in registers, spill bytes or retries.

Columns and where they come from (all compiler counters):
    code_size    bytes the packer wrote                 (LCO_COMPILE_STATS)
    sgpr, vgpr   the peak the allocator reported        (tool summary)
    checks       surviving CHECK instructions           (LCO_WAITCNT_STATS)
    spill_bytes  shared memory a spill retry reserved   (LCO_IR_SPILL_STATS)
    retries      how many allocation retries ran        (LCO_IR_SPILL_STATS)
    jit_ms       CPU time of one compile (user+sys), which excludes the
                 wall-clock noise of a loaded machine.  --compare prints the
                 change but does not gate on it: at this corpus size most of
                 the time is process start-up.
"""

import argparse
import glob
import os
import re
import resource
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MESA = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
CORPUS = os.path.join(HERE, "corpus")

# A corpus entry is one program: the files a single GLSL link produces, so the
# stages of one program share a stem (basic.vert + basic.frag).  A compute
# shader never links with anything, so it is always its own program even when
# it shares a stem with a graphics pair.
PER_PROGRAM_ENV = {
    "hailstone_xfb": {"LCO_XFB_VARYINGS": "1"},
}

GRAPHICS_STAGES = {".vert": 0, ".tesc": 1, ".tese": 2, ".geom": 3, ".frag": 4}
COMPUTE_STAGES = {".comp"}

SUMMARY_RE = re.compile(
    r"^MESA_SHADER_\w+: (\w+)(?: \((\d+) instructions, (\d+) SGPR, "
    r"(\d+) VGPR\))?", re.MULTILINE)
COMPILE_RE = re.compile(r"instructions=(\d+) bytes=(\d+)")
CHECKS_RE = re.compile(r"checks=(\d+) blocks=(\d+)")
RETRY_RE = re.compile(r"retry\[\d+\]:.*?shared=(\d+)")
# What the spill itself reserved, reported when it parks without a retry: the
# pressure shader spills 72 values into 2304 bytes of shared memory.
SPILL_RE = re.compile(r"ir-spill: parked=\d+ slots=\d+ shared=(\d+)")

OK_STATUS = "ok"


def programs():
    """Group the corpus files into programs, in a stable order."""
    graphics, compute = {}, {}
    for path in sorted(glob.glob(os.path.join(CORPUS, "*"))):
        extension = os.path.splitext(path)[1]
        stem = os.path.splitext(os.path.basename(path))[0]
        if extension in GRAPHICS_STAGES:
            graphics.setdefault(stem, []).append((GRAPHICS_STAGES[extension],
                                                  path))
        elif extension in COMPUTE_STAGES:
            compute[stem] = path

    entries = []
    for stem, files in sorted(graphics.items()):
        entries.append((stem, [path for _, path in sorted(files)]))
    for stem, path in sorted(compute.items()):
        # Keep the file's own name when a graphics program shares the stem.
        name = stem + ".comp" if stem in graphics else stem
        entries.append((name, [path]))
    return sorted(entries)


def compiler_path(build):
    return os.path.join(MESA, build, "src", "loonggpu", "compiler",
                        "lco_glsl_compile")


def run_one(compiler, name, files):
    environment = dict(os.environ)
    environment.update({
        "MESA_SHADER_CACHE_DISABLE": "true",
        # The corpus has compute shaders with more than one storage buffer
        # (batch.comp reads one and writes another); the descriptor table has
        # to be sized for them or the compile fails on the root offset.  This
        # is a compile-only switch - it changes no shader code.
        "LCO_SSBO_SLOTS": "1",
        "LCO_COMPILE_STATS": "1",
        "LCO_WAITCNT_STATS": "1",
        "LCO_TIME_STAGES": "1",
        "LCO_IR_SPILL_STATS": "1",
    })
    environment.update(PER_PROGRAM_ENV.get(name, {}))

    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        finished = subprocess.run([compiler] + list(files), env=environment,
                                  capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu_ms = ((usage_after.ru_utime - usage_before.ru_utime) +
              (usage_after.ru_stime - usage_before.ru_stime)) * 1000.0

    summaries = SUMMARY_RE.findall(finished.stdout)
    if (finished.returncode != 0 or not summaries or
            any(status != OK_STATUS for status, _, _, _ in summaries)):
        detail = (finished.stdout + finished.stderr).strip().splitlines()
        return None, detail[-1] if detail else "no output"

    # A program with several stages (vertex + fragment) reports one set of
    # counters per stage: size and checks add up, the register peaks do not.
    compiled = COMPILE_RE.findall(finished.stderr)
    checks = CHECKS_RE.findall(finished.stderr)
    spill = [int(value) for value in SPILL_RE.findall(finished.stderr)]
    spill += [int(value) for value in RETRY_RE.findall(finished.stderr)]

    return {
        "name": name,
        "code_size": sum(int(bytes_written) for _, bytes_written in compiled),
        "sgpr": max(int(summary[2] or 0) for summary in summaries),
        "vgpr": max(int(summary[3] or 0) for summary in summaries),
        "checks": sum(int(checks_seen) for checks_seen, _ in checks),
        "spill_bytes": max(spill) if spill else 0,
        "retries": len(spill),
        "jit_ms": round(cpu_ms, 2),
    }, ""


COLUMNS = ["name", "code_size", "sgpr", "vgpr", "checks", "spill_bytes",
           "retries", "jit_ms"]


def render(rows):
    lines = ["\t".join(COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(row[column]) for column in COLUMNS))
    return "\n".join(lines) + "\n"


def read_table(path):
    with open(path, encoding="utf-8") as table:
        header = table.readline().rstrip("\n").split("\t")
        rows = {}
        for line in table:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                continue
            entry = dict(zip(header, fields))
            rows[entry["name"]] = entry
        return rows


def compare(rows, baseline_path):
    baseline = read_table(baseline_path)
    problems = []
    for row in rows:
        reference = baseline.get(row["name"])
        if reference is None:
            print("new: %s (not in the baseline)" % row["name"])
            continue
        for column in ("sgpr", "vgpr", "spill_bytes", "retries"):
            if row[column] > int(reference[column]):
                problems.append("%s: %s %d -> %d" % (
                    row["name"], column, int(reference[column]), row[column]))
        for column, allowed in (("code_size", 2.0), ("checks", 5.0)):
            before = int(reference[column])
            after = row[column]
            if before and after > before * (1.0 + allowed / 100.0):
                problems.append("%s: %s %d -> %d (%+.1f%%, limit %+.0f%%)" % (
                    row["name"], column, before, after,
                    100.0 * (after - before) / before, allowed))
    for name in baseline:
        if name not in {row["name"] for row in rows}:
            print("missing: %s (in the baseline, not compiled)" % name)
    if problems:
        print("metrics regressed:", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        return 1
    print("metrics within limits against %s" % baseline_path)
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default="build-ngl",
                        help="meson build directory (default: build-ngl)")
    parser.add_argument("--write", metavar="PATH",
                        help="write the table to PATH")
    parser.add_argument("--compare", metavar="PATH",
                        help="compare against a baseline table")
    arguments = parser.parse_args()

    compiler = compiler_path(arguments.build)
    if not os.path.exists(compiler):
        parser.error("no compiler at %s" % compiler)

    rows, failures = [], []
    for name, files in programs():
        row, error = run_one(compiler, name, files)
        if row is None:
            failures.append("%s: %s" % (name, error))
        else:
            rows.append(row)

    table = render(rows)
    if arguments.write:
        with open(arguments.write, "w", encoding="utf-8") as output:
            output.write(table)
    sys.stdout.write(table)

    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        return 1
    if arguments.compare:
        return compare(rows, arguments.compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
