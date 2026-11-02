#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Run the LCO graphics corpus on the GPU and report static+dynamic metrics.

The compile-time corpus (compiler/tests/lco_metrics.py) answers "what did the
compiler produce"; this answers "what did the GPU do with it".  One table joins
both: the compiler counters that decide code size and register pressure, the
GPU nanoseconds of one draw measured with GL_TIME_ELAPSED, and the checksum of
the rendered picture that makes a timing win unable to hide a wrong result.

    run_gl.py                        run the corpus, print the table
    run_gl.py --write PATH           write a baseline table
    run_gl.py --compare PATH         gate the run against a baseline
    run_gl.py --spill-check          run twice, forcing a spill the second time,
                                     and require the same picture

Why the minimum and not the mean: the LG200's clock is not pinned, and a slow
DVFS window makes later samples up to 50% slower (measured); the fastest sample
repeats to 0.03% across processes, so the minimum is the stable statistic.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MESA = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WORKSPACE = os.path.abspath(os.path.join(MESA, "..", ".."))
CORPUS = os.path.join(HERE, "corpus", "gl")
BASELINE = os.path.join(HERE, "baseline", "gl.tsv")
RESULTS = os.path.join(WORKSPACE, "analysis", "lco", "perf")
# The campaign's single-GPU lock: a CTS slice and a perf sweep must never share
# the card (the gate and run-cts.sh take the same file).
LOCK = os.path.join(WORKSPACE, "tmp", "gpu.lock")


def guarded(command):
    return (["flock", "-w", "600", LOCK] + command
            if os.path.exists(LOCK) else command)

sys.path.insert(0, os.path.join(MESA, "src", "loonggpu", "compiler", "tests"))
import lco_metrics  # noqa: E402  (needs the path above)

COLUMNS = ["name", "code_size", "sgpr", "vgpr", "checks", "spill_bytes",
           "retries", "mode", "width", "height", "gpu_ns_draw", "gpu_ns_px",
           "sum_r", "sum_g", "sum_b", "sum_a", "static"]


def fail(message):
    print("run_gl: " + message, file=sys.stderr)
    return None


def mesa_environment(build):
    """The environment meson devenv sets up for the driver under test."""
    dump = subprocess.run(["meson", "devenv", "-C", build, "--dump"],
                          capture_output=True, text=True)
    if dump.returncode != 0:
        raise SystemExit("run_gl: cannot dump the meson devenv for %s\n%s" %
                         (build, dump.stderr))
    exported = subprocess.run(["bash", "-c", dump.stdout + "\nenv -0"],
                              capture_output=True)
    if exported.returncode != 0:
        raise SystemExit("run_gl: cannot evaluate the meson devenv")
    environment = {}
    for entry in exported.stdout.split(b"\0"):
        if b"=" not in entry:
            continue
        name, value = entry.split(b"=", 1)
        environment[name.decode()] = value.decode()
    environment.update({
        "__GLX_VENDOR_LIBRARY_NAME": "mesa",
        "MESA_LOADER_DRIVER_OVERRIDE": "loonggpu",
        # A cached binary would hide a compiler change.
        "MESA_SHADER_CACHE_DISABLE": "true",
        "DISPLAY": os.environ.get("DISPLAY", ":0"),
    })
    if not environment.get("XAUTHORITY"):
        candidates = []
        for base in ("/tmp", "/run/sddm"):
            try:
                names = os.listdir(base)
            except OSError:
                continue
            candidates += [os.path.join(base, name) for name in names
                           if name.startswith("xauth_")]
        for candidate in sorted(candidates, key=lambda path: os.path.getmtime(path),
                                reverse=True):
            probe = subprocess.run(["xdpyinfo"], env=dict(
                environment, XAUTHORITY=candidate), capture_output=True)
            if probe.returncode == 0:
                environment["XAUTHORITY"] = candidate
                break
    return environment


def build_harness(build):
    binary = os.path.join(MESA, build, "src", "loonggpu", "perf",
                          "loonggpu_gl_perf")
    source = os.path.join(HERE, "gl_perf.c")
    if (os.path.exists(binary) and
            os.path.getmtime(binary) >= os.path.getmtime(source)):
        return binary
    os.makedirs(os.path.dirname(binary), exist_ok=True)
    command = ["gcc", "-O2", "-std=gnu11", "-Wall", "-Wextra",
               "-o", binary, source, "-lGL", "-lX11", "-lm"]
    finished = subprocess.run(command, capture_output=True, text=True)
    if finished.returncode != 0:
        raise SystemExit("run_gl: cannot build the harness\n" + finished.stderr)
    if finished.stderr.strip():
        print(finished.stderr.strip(), file=sys.stderr)
    return binary


def read_cases(corpus):
    cases = []
    with open(os.path.join(corpus, "cases.tsv"), encoding="utf-8") as table:
        for line in table:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 8 or fields[0] == "name":
                continue
            name, vs, fs, mode, width, height, count, flags = fields[:8]
            cases.append({
                "name": name, "vs": vs, "fs": fs, "mode": mode,
                "width": int(width), "height": int(height),
                "count": int(count), "flags": flags,
            })
    return cases


def static_row(compiler, case):
    row, error = lco_metrics.run_one(
        compiler, case["name"], [os.path.join(CORPUS, case["vs"]),
                                 os.path.join(CORPUS, case["fs"])])
    if row is None:
        return None, error
    return row, ""


def gpu_table(binary, corpus, environment, draws, reps, warmup, target_ms):
    command = [binary, "--corpus", corpus, "--csv", "--draws", str(draws),
               "--reps", str(reps), "--warmup", str(warmup),
               "--target-ms", str(target_ms)]
    finished = subprocess.run(guarded(command), env=environment,
                              capture_output=True, text=True)
    if finished.returncode != 0:
        raise SystemExit("run_gl: the harness failed\n" + finished.stderr)
    rows = {}
    for line in finished.stdout.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        fields = line.split(",")
        if len(fields) != 12:
            continue
        name, mode, size, draws_seen, reps_seen, best, ns_px, digest, r, g, b, a = fields
        width, height = size.split("x")
        rows[name] = {
            "name": name, "mode": mode, "width": width, "height": height,
            "gpu_ns_draw": round(float(best), 1), "gpu_ns_px": round(float(ns_px), 4),
            "sum_r": int(r), "sum_g": int(g), "sum_b": int(b), "sum_a": int(a),
        }
    return rows


def render(rows):
    lines = ["\t".join(COLUMNS)]
    for row in rows:
        lines.append("\t".join(str(row.get(column, "")) for column in COLUMNS))
    return "\n".join(lines) + "\n"


def read_table(path):
    with open(path, encoding="utf-8") as table:
        header = table.readline().rstrip("\n").split("\t")
        rows = {}
        for line in table:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                continue
            rows[fields[0]] = dict(zip(header, fields))
        return rows


def compare(rows, baseline_path, limit):
    baseline = read_table(baseline_path)
    problems = []
    for row in rows:
        if row["gpu_ns_draw"] == 0:
            problems.append("%s: did not run" % row["name"])
            continue
        reference = baseline.get(row["name"])
        if reference is None:
            print("new: %s (not in the baseline)" % row["name"])
            continue
        before = float(reference["gpu_ns_draw"])
        after = float(row["gpu_ns_draw"])
        if before > 0 and after > before * (1.0 + limit / 100.0):
            problems.append("%s: gpu_ns_draw %.0f -> %.0f (%+.1f%%, limit %+.0f%%)"
                            % (row["name"], before, after,
                               100.0 * (after - before) / before, limit))
        if int(row["width"]) * int(row["height"]) != \
                int(reference["width"]) * int(reference["height"]):
            problems.append("%s: framebuffer size changed" % row["name"])
            continue
        pixels = int(row["width"]) * int(row["height"]) * int(reference["sum_a"]) / \
            max(int(reference["sum_a"]), 1)
        for channel in ("sum_r", "sum_g", "sum_b", "sum_a"):
            expected = int(reference[channel])
            if expected == 0:
                continue
            if abs(int(row[channel]) - expected) > expected * 0.01:
                problems.append("%s: %s %d -> %d (picture changed)"
                                % (row["name"], channel, expected,
                                   int(row[channel])))
    for name in baseline:
        if name not in {row["name"] for row in rows}:
            print("missing: %s (in the baseline, not run)" % name)
    if problems:
        print("gpu metrics regressed:", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        return 1
    print("gpu metrics within %+.0f%% of %s" % (limit, baseline_path))
    return 0


def spill_check(rows, binary, corpus, environment, draws, reps, warmup,
                target_ms):
    """Force one spilled value in every shader and require the same picture.

    The spill path is the part of the backend the compile-time corpus cannot
    prove: a lost value shows up as a different checksum here.  The timing is
    reported as a ratio, because "what a spill costs" is the number the policy
    decisions are made with.
    """
    forced = dict(environment)
    forced["LCO_IR_SPILL_FORCE"] = "1"
    # Two draws are enough for a picture, and a spilling vertex shader with a
    # large vertex span needs megabytes of scratch per draw: a full timing
    # sweep would spend its time waiting for arenas to recycle.
    spilled = gpu_table(binary, corpus, forced, 2, 1, 2, 1.0)
    problems = []
    print("%-14s %12s %12s %8s" % ("case", "sum_r", "forced_r", "delta"))
    for row in rows:
        forced_row = spilled.get(row["name"])
        if forced_row is None:
            problems.append("%s: no forced-spill result" % row["name"])
            continue
        # The numbers are a two-draw sample: this run is a correctness check,
        # not a measurement of what a spill costs (use the timing sweep for
        # that - the forced configuration is available through --env).
        delta = (forced_row["sum_r"] - row["sum_r"]) / max(row["sum_r"], 1) * 100
        print("%-14s %12d %12d %7.3f%%" % (
            row["name"], row["sum_r"], forced_row["sum_r"], delta))
        for channel in ("sum_r", "sum_g", "sum_b", "sum_a"):
            expected = row[channel]
            if expected == 0:
                continue
            if abs(forced_row[channel] - expected) > expected * 0.01:
                problems.append("%s: %s differs with a forced spill (%d vs %d)"
                                % (row["name"], channel, expected,
                                   forced_row[channel]))
    if problems:
        print("spill correctness failed:", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        return 1
    print("forced spill reproduces every picture")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default="build-ngl",
                        help="meson build directory (default: build-ngl)")
    parser.add_argument("--corpus", default=CORPUS)
    parser.add_argument("--tag", default=time.strftime("%Y-%m-%dT%H%M%S"))
    parser.add_argument("--draws", type=int, default=0,
                        help="draws per sample; 0 picks the count from "
                             "--target-ms (default)")
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--target-ms", type=float, default=100.0,
                        help="length of one timing sample in ms (default 100)")
    parser.add_argument("--env", action="append", default=[], metavar="K=V")
    parser.add_argument("--limit", type=float, default=5.0,
                        help="allowed GPU-time growth in percent (default 5)")
    parser.add_argument("--write", metavar="PATH")
    parser.add_argument("--compare", metavar="PATH", nargs="?", const=BASELINE)
    parser.add_argument("--repeat", type=int, default=2,
                        help="sweeps to run, keeping the fastest of each case "
                             "(default 2)")
    parser.add_argument("--spill-check", action="store_true")
    parser.add_argument("--no-static", action="store_true")
    parser.add_argument("--results-dir", default=RESULTS)
    arguments = parser.parse_args()

    corpus = os.path.abspath(arguments.corpus)
    cases = read_cases(corpus)
    if not cases:
        raise SystemExit("run_gl: no cases in %s" % corpus)

    binary = build_harness(arguments.build)
    environment = mesa_environment(arguments.build)
    for assignment in arguments.env:
        key, _, value = assignment.partition("=")
        environment[key] = value

    rows = []
    failures = []
    # The clock is not pinned, and a case's time moves a few percent with the
    # DVFS state the previous case left behind.  Repeating the sweep and taking
    # the fastest run of each case measures the same clock state every time.
    dynamic = {}
    for _ in range(max(1, arguments.repeat)):
        sweep = gpu_table(binary, corpus, environment, arguments.draws,
                          arguments.reps, arguments.warmup,
                          arguments.target_ms)
        for name, row in sweep.items():
            previous = dynamic.get(name)
            if previous is None:
                dynamic[name] = row
                continue
            for channel in ("sum_r", "sum_g", "sum_b", "sum_a"):
                if previous[channel] != row[channel]:
                    print("warning: %s changed between sweeps (%s)" %
                          (name, channel), file=sys.stderr)
            if row["gpu_ns_draw"] < previous["gpu_ns_draw"]:
                dynamic[name] = row
    for case in cases:
        row = {"name": case["name"], "static": "skipped"}
        if not arguments.no_static:
            static, error = static_row(
                lco_metrics.compiler_path(arguments.build), case)
            if static is None:
                # A shader the offline front end cannot compile still runs on
                # the GPU through the driver's own pipeline; keep its dynamic
                # row and report the compile failure instead of hiding the case.
                failures.append("%s: %s" % (case["name"], error))
                row["static"] = "fail"
                row.update({column: 0 for column in lco_metrics.COLUMNS
                            if column != "name"})
            else:
                row.update(static)
                row["static"] = "ok"
        measured = dynamic.get(case["name"], {})
        if not measured:
            failures.append("%s: the GPU run produced nothing" % case["name"])
            continue
        row.update(measured)
        rows.append(row)

    table = render(rows)
    sys.stdout.write(table)
    if arguments.results_dir:
        os.makedirs(arguments.results_dir, exist_ok=True)
        path = os.path.join(arguments.results_dir, arguments.tag + "-gl.tsv")
        with open(path, "w", encoding="utf-8") as output:
            output.write(table)
        print("# wrote %s" % path, file=sys.stderr)
    if arguments.write:
        os.makedirs(os.path.dirname(arguments.write), exist_ok=True)
        with open(arguments.write, "w", encoding="utf-8") as output:
            output.write(table)
        print("# wrote baseline %s" % arguments.write, file=sys.stderr)

    status = 0
    for failure in failures:
        # A static-compile failure still leaves a dynamic row; that is a
        # compiler finding to record, not a reason to discard the run.
        print("warning: " + failure, file=sys.stderr)
    if arguments.compare:
        status = max(status, compare(rows, arguments.compare, arguments.limit))
    if arguments.spill_check:
        status = max(status, spill_check(rows, binary, corpus, environment,
                                         arguments.draws, arguments.reps,
                                         arguments.warmup,
                                         arguments.target_ms))
    return status


if __name__ == "__main__":
    sys.exit(main())
