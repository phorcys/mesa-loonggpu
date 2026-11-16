#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Measure packed code, register demand, spills and compiler CPU time offline.

Use --build DIR to choose a build, --write PATH to record a table and
--compare PATH --report to review differences against a previous measurement.
Wait distances use the final instruction order within each block.
"""
import argparse
import glob
import json
import os
import resource
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MESA = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

# The programs this baseline covers: the review corpus and the shapes that the
# pass tests use.  Both are the compiler's own fixtures, so a regression in
# either is a regression in what the suite compiles.
CORPUS_DIRS = [os.path.join(HERE, "corpus"), os.path.join(HERE, "shapes")]

# A corpus entry is one program: the files a single GLSL link produces, so the
# stages of one program share a stem (basic.vert + basic.frag).  A compute
# shader never links with anything, so it is always its own program even when
# it shares a stem with a graphics pair.
PER_PROGRAM_ENV = {
    "hailstone_xfb": {"LCO_XFB_VARYINGS": "1"},
    # The corpus has compute shaders with more than one storage buffer
    # (batch.comp reads one and writes another); the descriptor table has to be
    # sized for them or the compile fails on the root offset.  This is a
    # compile-only switch - it changes no shader code.
    "*": {"LCO_SSBO_SLOTS": "1"},
}

GRAPHICS_STAGES = {".vert": 0, ".tesc": 1, ".tese": 2, ".geom": 3, ".frag": 4}
COMPUTE_STAGES = {".comp"}

# CPU samples per program; the minimum is recorded (see run_one).
TIME_SAMPLES = 3


def programs():
    """Group the corpus and shape files into programs, in a stable order."""
    graphics, compute = {}, {}
    for directory in CORPUS_DIRS:
        for path in sorted(glob.glob(os.path.join(directory, "*"))):
            extension = os.path.splitext(path)[1]
            stem = os.path.splitext(os.path.basename(path))[0]
            # Shapes reuse names the corpus also has (fullscreen.vert exists in
            # both); the shape is a different program, so keep the directory in
            # the key and print it in the name.
            key = stem if directory == CORPUS_DIRS[0] else stem + "@shapes"
            if extension in GRAPHICS_STAGES:
                graphics.setdefault(key, []).append((GRAPHICS_STAGES[extension],
                                                     path))
            elif extension in COMPUTE_STAGES:
                compute[key] = path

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
    environment["MESA_SHADER_CACHE_DISABLE"] = "true"
    for pattern, extra in PER_PROGRAM_ENV.items():
        if pattern == "*" or pattern == name:
            environment.update(extra)

    # Collect counters in a separate process so hashing and writing the ledger
    # do not contribute to compilation CPU time.
    try:
        finished = subprocess.run([compiler, "--stats-json", *files], env=environment,
                                  capture_output=True, text=True, timeout=300)
        if finished.returncode:
            return None, (finished.stderr or finished.stdout or f"exit {finished.returncode}").strip()[-400:]
        stages = [row for line in finished.stdout.splitlines()
                  if line.startswith("{") and (row := json.loads(line))["event"] == "result"]
        requested = sorted((GRAPHICS_STAGES | {".comp": 5})[os.path.splitext(f)[1]]
                           for f in files)
        if [s["stage"] for s in stages] != requested or any(s["status"] for s in stages):
            return None, "missing or failed requested stage"
        times = []
        for _ in range(TIME_SAMPLES):
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            run = subprocess.run([compiler, *files], env=environment, capture_output=True,
                                 text=True, timeout=300)
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            if run.returncode:
                return None, (run.stderr or run.stdout or f"exit {run.returncode}").strip()[-400:]
            times.append((after.ru_utime - before.ru_utime +
                          after.ru_stime - before.ru_stime) * 1000.0)
    except subprocess.TimeoutExpired:
        return None, "timeout"

    # A program with several stages (vertex + fragment) reports one set of
    # counters per stage: size, instructions and checks add up, the register
    # peaks do not.
    instructions = sum(s["instructions"] for s in stages)
    checks_total = sum(s["checks"] for s in stages)
    distance = sum(s["wait_gap_instructions"] for s in stages)
    samples = sum(s["wait_gap_samples"] for s in stages)

    return {
        "name": name,
        "stages": stages,
        "instructions": instructions,
        "code_size": sum(s["code_size"] for s in stages),
        "sgpr": max(s["sgpr"] for s in stages),
        "vgpr": max(s["vgpr"] for s in stages),
        "checks": checks_total,
        **{key: reduce(stage[key] for stage in stages) if all(key in stage for stage in stages) else "NA"
           for key, reduce in (("gate_values", sum), ("gate_fills", sum), ("gate_spills", sum),
                               ("mask_peak_live", max), ("vector_selects", sum), ("entry_captures", sum),
                               ("phi_transfer_words", sum), ("gate_fill_moves", sum), ("predicate_saves", sum))},
        "checks_by_domain": (",".join(str(sum(s["checks_by_domain"][mask] for s in stages))
                                     for mask in range(16))
                             if all("checks_by_domain" in s for s in stages) else "NA"),
        "checks_per_1k": (round(1000.0 * checks_total / instructions, 1)
                          if instructions else 0.0),
        "mean_wait_gap": round(distance / samples, 2) if samples else 0.0,
        "ir_spill_loads": sum(s["ir_spill_loads"] for s in stages),
        "ir_spill_stores": sum(s["ir_spill_stores"] for s in stages),
        "shared_bytes": max(stage["shared_bytes"] for stage in stages),
        "scratch_bytes_per_invocation": max(stage["scratch_bytes_per_invocation"] for stage in stages),
        "retries": sum(max(0, s["engine_attempts"] - 1) for s in stages),
        "jit_ms": round(min(times), 2),
    }, ""


COLUMNS = ["name", "instructions", "code_size", "sgpr", "vgpr", "checks",
           "checks_by_domain", "checks_per_1k", "mean_wait_gap", "ir_spill_loads", "ir_spill_stores",
           "shared_bytes", "scratch_bytes_per_invocation", "retries", "jit_ms",
           "gate_values", "gate_fills", "gate_spills", "mask_peak_live", "vector_selects",
           "entry_captures", "phi_transfer_words", "gate_fill_moves", "predicate_saves"]

def render(rows):
    lines = ["\t".join(COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(row[column]) for column in COLUMNS))
    return "\n".join(lines) + "\n"


def render_with_note(rows):
    """The table with the header a reader needs to trust it."""
    header = [
        "# LCO compile metrics: every column is a compiler counter or CPU time,",
        "# measured offline. mean_wait_gap is the final block-local instruction",
        "# distance from the last known producer of each class to its draining check.",
        "# checks_by_domain counts CHECK instructions by encoded mask 0..15. Cross-block gaps are unmeasured.",
        "# Gate counters describe the packed candidate. mask_peak_live is the maximum simultaneous gate demand.",
        "# Transfers are counted in final code. Phi words include cycle moves; predicate saves exclude entry captures.",
        "# IR spill counts are static accesses introduced by the machine IR spiller.",
        "# Regenerate with tests/lco_metrics.py --write tests/metrics-baseline.tsv",
    ]
    return "\n".join(header) + "\n" + render(rows)


def read_table(path):
    with open(path, encoding="utf-8") as table:
        header = None
        rows = {}
        for line in table:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if header is None:
                header = fields
                continue
            if len(fields) != len(header):
                continue
            entry = dict(zip(header, fields))
            rows[entry["name"]] = entry
        return rows


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def numeric(entry, column):
    return as_float(entry.get(column, "nan"))


def diff_rows(rows, baseline_path):
    """The (name, column, before, after, percent) rows that moved, plus the
    programs that appeared or disappeared.  A column the baseline does not have
    yet is reported once per program as "new column", so an old table still
    produces a readable report instead of a traceback."""
    baseline = read_table(baseline_path)
    seen = set()
    moved, appeared, vanished, new_columns = [], [], [], []
    for row in rows:
        seen.add(row["name"])
        reference = baseline.get(row["name"])
        if reference is None:
            appeared.append(row["name"])
            continue
        for column in COLUMNS:
            if column == "name":
                continue
            before = numeric(reference, column)
            after = as_float(row[column])
            if before != before or after != after:
                if column not in reference:
                    new_columns.append("%s.%s" % (row["name"], column))
                continue
            if before == after:
                continue
            percent = ((after - before) / before * 100.0) if before else float("inf")
            # jit_ms is recorded for context, not diffed: even min-of-3 moves
            # by 20-40% between runs when another build tree is linking.
            if column == "jit_ms":
                continue
            moved.append((row["name"], column, before, after, percent))
    vanished = [name for name in baseline if name not in seen]
    return moved, appeared, vanished, new_columns


def print_diff(moved, appeared, vanished, new_columns):
    for name, column, before, after, percent in moved:
        print("  %-24s %-18s %10s -> %-10s %+7.1f%%" %
              (name, column, ("%g" % before), ("%g" % after), percent))
    for name in appeared:
        print("  %-24s %-18s %10s -> %-10s %+7s    %s" %
              (name, "(program)", "-", "-", "", "new (not in the baseline)"))
    for name in vanished:
        print("  %-24s %-18s %10s -> %-10s %+7s    %s" %
              (name, "(program)", "-", "-", "", "missing (in the baseline, not compiled)"))
    if new_columns:
        print("  %d values have no baseline column (older table): %s" %
              (len(new_columns), " ".join(new_columns[:6])))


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
    parser.add_argument("--report", action="store_true",
                        help="with --compare: print only the rows that moved and "
                             "never fail (the review mode)")
    parser.add_argument("--json", metavar="PATH", help="write program metrics and individual stage records")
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

    if arguments.json and not failures:
        with open(arguments.json, "w", encoding="utf-8") as output:
            json.dump(rows, output, indent=2)
            output.write("\n")
    if arguments.write:
        if failures:
            for failure in failures:
                print(failure, file=sys.stderr)
            print("retaining the baseline because some programs failed", file=sys.stderr)
            return 1
        with open(arguments.write, "w", encoding="utf-8") as output:
            output.write(render_with_note(rows))
    elif not arguments.compare:
        # --compare prints the diff, not 50 unchanged rows; --write writes the
        # baseline.  Plain invocation still prints the table.
        sys.stdout.write(render(rows))

    for failure in failures:
        print(failure, file=sys.stderr)

    if arguments.compare:
        moved, appeared, vanished, new_columns = diff_rows(rows, arguments.compare)
        print("compare against %s: %d programs, %d columns moved, "
              "%d new, %d missing" % (arguments.compare, len(rows), len(moved),
                                      len(appeared), len(vanished)),
              file=sys.stderr)
        print_diff(moved, appeared, vanished, new_columns)
        if arguments.report:
            return 0
        return int(bool(vanished))
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
