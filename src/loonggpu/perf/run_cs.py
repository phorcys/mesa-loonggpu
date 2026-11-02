#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Run the LCO compute corpus on the GPU and report static+dynamic metrics.

The graphics half (run_gl.py) measures a draw with a hardware timestamp.  This
driver has no Vulkan timestamp - loongvk_query.c says the LG200 exposes no
native timestamp register, so a VkQueryPool timestamp is a host clock - so the
compute half measures a GPU-bound batch: the same dispatch recorded N times in
one command buffer, submitted once, timed from submit to fence, and verified
word for word against a CPU reference.

    run_cs.py                     run the corpus, print the table
    run_cs.py --write PATH        write a baseline table
    run_cs.py --compare PATH      gate against a baseline
    run_cs.py --spill-check       force a spill in every kernel and require the
                                  same output (the LDS carrier on hardware)
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MESA = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WORKSPACE = os.path.abspath(os.path.join(MESA, "..", ".."))
CORPUS = os.path.join(HERE, "corpus", "cs")
BASELINE = os.path.join(HERE, "baseline", "cs.tsv")
RESULTS = os.path.join(WORKSPACE, "analysis", "lco", "perf")
LOCK = os.path.join(WORKSPACE, "tmp", "gpu.lock")


def guarded(command):
    return (["flock", "-w", "600", LOCK] + command
            if os.path.exists(LOCK) else command)

sys.path.insert(0, os.path.join(MESA, "src", "loonggpu", "compiler", "tests"))
import lco_metrics  # noqa: E402

# The kernels bind two SSBOs and a UBO; the standalone front end passes binding
# numbers where the driver passes byte offsets, so the offline compile needs the
# slot convention the Vulkan frontend uses (see lco_glsl_compile.c).
os.environ["LCO_SSBO_SLOTS"] = "1"

COLUMNS = ["name", "code_size", "sgpr", "vgpr", "checks", "spill_bytes",
           "retries", "count", "local", "ns_dispatch", "ns_item", "mismatches"]


def read_cases(corpus):
    cases = []
    with open(os.path.join(corpus, "cases.tsv"), encoding="utf-8") as table:
        for line in table:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.split()
            if len(fields) < 6 or fields[0] == "name":
                continue
            cases.append({
                "name": fields[0], "source": fields[1], "verify": fields[2],
                "count": int(fields[3]), "local": int(fields[4]),
                "iterations": int(fields[5]),
            })
    return cases


def build_harness(build):
    binary = os.path.join(MESA, build, "src", "loonggpu", "perf",
                          "loonggpu_vk_compute")
    source = os.path.join(HERE, "vk_compute.c")
    if (os.path.exists(binary) and
            os.path.getmtime(binary) >= os.path.getmtime(source)):
        return binary
    os.makedirs(os.path.dirname(binary), exist_ok=True)
    finished = subprocess.run(
        ["gcc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-o", binary, source,
         "-lvulkan"], capture_output=True, text=True)
    if finished.returncode != 0:
        raise SystemExit("run_cs: cannot build the harness\n" + finished.stderr)
    if finished.stderr.strip():
        print(finished.stderr.strip(), file=sys.stderr)
    return binary


def compile_spirv(corpus, case, build):
    """glslc is the front end; the SPIR-V is what the driver consumes."""
    out = os.path.join(MESA, build, "src", "loonggpu", "perf", "corpus-cs")
    os.makedirs(out, exist_ok=True)
    spv = os.path.join(out, case["name"] + ".spv")
    source = os.path.join(corpus, case["source"])
    if not os.path.exists(spv) or os.path.getmtime(spv) < os.path.getmtime(source):
        finished = subprocess.run(
            ["glslc", "-fshader-stage=compute", "-O", "-o", spv, source],
            capture_output=True, text=True)
        if finished.returncode != 0:
            raise SystemExit("run_cs: glslc failed for %s\n%s" %
                             (case["name"], finished.stderr))
    return spv


def icd_path(build):
    return os.path.join(MESA, build, "src", "loonggpu", "vulkan",
                        "loongvk_devenv_icd.loongarch64.json")


def run_case(binary, spv, case, environment):
    command = [binary, "--spv", spv, "--kernel", case["name"],
               "--verify", case["verify"], "--count", str(case["count"]),
               "--local", str(case["local"]),
               "--iterations", str(case["iterations"]), "--csv"]
    finished = subprocess.run(guarded(command), env=environment,
                              capture_output=True, text=True, timeout=600)
    fields = [line for line in finished.stdout.splitlines()
              if not line.startswith("#") and line.strip()]
    if not fields:
        return None, (finished.stderr.strip() or "no output")
    row = fields[-1].split(",")
    if len(row) != 9:
        return None, "unexpected output: " + fields[-1]
    return {
        "ns_dispatch": round(float(row[5]), 1),
        "ns_item": round(float(row[6]), 4),
        "mismatches": int(row[7]),
    }, ""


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
        if row["mismatches"]:
            problems.append("%s: %d output words differ from the reference" %
                            (row["name"], row["mismatches"]))
        reference = baseline.get(row["name"])
        if reference is None:
            print("new: %s (not in the baseline)" % row["name"])
            continue
        before, after = float(reference["ns_dispatch"]), float(row["ns_dispatch"])
        if before > 0 and after > before * (1.0 + limit / 100.0):
            problems.append("%s: ns_dispatch %.0f -> %.0f (%+.1f%% > %+.0f%%)" %
                            (row["name"], before, after,
                             100.0 * (after - before) / before, limit))
    for name in baseline:
        if name not in {row["name"] for row in rows}:
            print("missing: %s (in the baseline, not run)" % name)
    if problems:
        print("compute metrics failed:", file=sys.stderr)
        for problem in problems:
            print("  " + problem, file=sys.stderr)
        return 1
    print("compute metrics within %+.0f%% of %s" % (limit, baseline_path))
    return 0


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", default="build-ngl")
    parser.add_argument("--corpus", default=CORPUS)
    parser.add_argument("--tag", default=time.strftime("%Y-%m-%dT%H%M%S"))
    parser.add_argument("--limit", type=float, default=10.0)
    parser.add_argument("--write", metavar="PATH")
    parser.add_argument("--compare", metavar="PATH", nargs="?", const=BASELINE)
    parser.add_argument("--spill-check", action="store_true")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--no-static", action="store_true")
    parser.add_argument("--results-dir", default=RESULTS)
    arguments = parser.parse_args()

    corpus = os.path.abspath(arguments.corpus)
    cases = read_cases(corpus)
    if not cases:
        raise SystemExit("run_cs: no cases in %s" % corpus)
    binary = build_harness(arguments.build)
    environment = dict(os.environ)
    environment.update({
        "VK_DRIVER_FILES": icd_path(arguments.build),
        "VK_ICD_FILENAMES": icd_path(arguments.build),
        "MESA_SHADER_CACHE_DISABLE": "true",
    })

    rows = []
    failures = []
    for case in cases:
        row = {"name": case["name"], "count": case["count"],
               "local": case["local"]}
        if not arguments.no_static:
            static, error = lco_metrics.run_one(
                lco_metrics.compiler_path(arguments.build), case["name"],
                [os.path.join(corpus, case["source"])])
            if static is None:
                failures.append("%s: %s" % (case["name"], error))
                row.update({column: 0 for column in lco_metrics.COLUMNS
                            if column != "name"})
            else:
                row.update(static)
        spv = compile_spirv(corpus, case, arguments.build)
        best = None
        for _ in range(max(1, arguments.repeat)):
            measured, error = run_case(binary, spv, case, environment)
            if measured is None:
                failures.append("%s: %s" % (case["name"], error))
                break
            if best is None or measured["ns_dispatch"] < best["ns_dispatch"]:
                best = measured
        if best is None:
            continue
        row.update(best)
        rows.append(row)

    table = render(rows)
    sys.stdout.write(table)
    if arguments.results_dir:
        os.makedirs(arguments.results_dir, exist_ok=True)
        path = os.path.join(arguments.results_dir, arguments.tag + "-cs.tsv")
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
        print("warning: " + failure, file=sys.stderr)
    if arguments.compare:
        status = max(status, compare(rows, arguments.compare, arguments.limit))
    if arguments.spill_check:
        forced = dict(environment)
        forced["LCO_IR_SPILL_FORCE"] = "1"
        problems = 0
        print("%-10s %10s %10s %8s" % ("case", "words", "bad", "ratio"))
        for case in cases:
            spv = compile_spirv(corpus, case, arguments.build)
            measured, error = run_case(binary, spv, case, forced)
            if measured is None:
                print("  %s: %s" % (case["name"], error), file=sys.stderr)
                problems += 1
                continue
            reference = next((r for r in rows if r["name"] == case["name"]), None)
            ratio = (measured["ns_dispatch"] / reference["ns_dispatch"]
                     if reference and reference["ns_dispatch"] else 0.0)
            print("%-10s %10d %10d %7.2fx" %
                  (case["name"], case["count"], measured["mismatches"], ratio))
            if measured["mismatches"]:
                problems += 1
        if problems:
            print("forced spill changed the output of %d kernel(s)" % problems,
                  file=sys.stderr)
            status = 1
        else:
            print("forced spill reproduces every output")
    return status


if __name__ == "__main__":
    sys.exit(main())
