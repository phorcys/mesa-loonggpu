#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Record LG200 compiler coverage on the standalone shader corpus."""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys

from lco_metrics import PER_PROGRAM_ENV, programs, read_table
from compile_results import stage_events

COMPILER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COMPILER_DIR))
from lco_opcodes import OPCODES


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def machine_inventory():
    pinned = COMPILER_DIR.parent / "isa/pinned/lg200-encoding.tsv"
    with pinned.open() as table:
        entries = list(csv.DictReader(table, delimiter="\t"))
    registered = defaultdict(list)
    for op in OPCODES:
        if op.machine:
            registered[op.machine].append(op.name)
    inventory = {}
    masks = defaultdict(lambda: defaultdict(list))
    for row in entries:
        name = row["mnemonic"]
        fmt = int(row["format_id"])
        mask = tuple(int(row[f"fixed_mask_{half}"], 16) for half in ("lo", "hi"))
        value = tuple(int(row[f"inst_{half}"], 16) & m for half, m in zip(("lo", "hi"), mask))
        masks[mask][value].append((fmt, name))
        inventory[name] = dict(format=fmt, signature=row["operand_signature"],
                               lco_ops=registered[name], selected=set(), packed=set())

    @lru_cache(maxsize=32768)
    def readings(lo, hi):
        return [candidate for (ml, mh), group in masks.items()
                for candidate in group.get((lo & ml, hi & mh), ())]

    return inventory, readings, sha256(pinned)


def corpus_digest(cases):
    digest = hashlib.sha256()
    for name, files, options, refused in sorted(cases):
        inputs = [[path.suffix, path.relative_to(COMPILER_DIR / "tests").as_posix(), sha256(path)]
                  for path in map(Path, files)]
        row = [name, {**PER_PROGRAM_ENV["*"], **options}, refused, inputs]
        line = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest.update((line + "\n").encode("utf-8"))
    return digest.hexdigest()


def corpus_cases():
    cases = [(name, files, PER_PROGRAM_ENV.get(name, {}), {}) for name, files in programs()]
    required = read_table(COMPILER_DIR / "tests/metrics-baseline.tsv")
    missing = required.keys() - {name for name, *_ in cases}
    if missing:
        raise ValueError(f"missing previously compiled programs: {sorted(missing)}")
    return cases, corpus_digest(cases)


def compare_stages(baseline, current, budget):
    """Compare stage results for identical linked inputs and input policies."""
    paired = []
    gained = []
    lost = []
    refused = []
    for name in sorted(baseline["programs"].keys() | current["programs"].keys()):
        before = baseline["programs"].get(name)
        after = current["programs"].get(name)
        if before and after and (before["inputs"], before["policy"]) != (after["inputs"], after["policy"]):
            lost.append(f"{name}: linked inputs or policy changed")
            continue
        old = {s["stage"]: s for s in before["results"]} if before else {}
        new = {s["stage"]: s for s in after["results"]} if after else {}
        for stage in sorted(old.keys() | new.keys()):
            key = f"{name}:{stage}"
            a, b = old.get(stage), new.get(stage)
            if b is None:
                lost.append(f"{key}: missing (was {a['failure_name']})")
            elif b["status"]:
                reason = b["failure_name"]
                if a and (a["status"], a["failure_name"]) != (b["status"], reason):
                    lost.append(f"{key}: {a['failure_name']} -> {reason}")
                else:
                    refused.append(f"{key}: {reason}")
            elif a is None or a["status"]:
                gained.append(key)
            else:
                paired.append((name, stage, a["instructions"], b["instructions"]))
    return {
        "baseline_corpus_sha256": baseline["corpus_sha256"],
        "candidate_corpus_sha256": current["corpus_sha256"],
        "instruction_budget_per_stage": budget,
        "paired_successes": len(paired),
        "paired_instruction_delta": sum(b - a for _, _, a, b in paired),
        "changed_stages": [dict(program=name, stage=stage, baseline=a, candidate=b,
                                delta=b - a, over_budget=b - a > budget)
                           for name, stage, a, b in paired if a != b],
        "added_successes": gained,
        "expected_refusals": refused,
        "regressions": lost,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, metavar="BASELINE",
                        help="pair stage costs against an earlier coverage JSON")
    parser.add_argument("--instruction-budget", type=int, default=0, metavar="WORDS",
                        help="report individual stage increases above this many instructions")
    args = parser.parse_args()
    if args.instruction_budget < 0:
        parser.error("instruction budget must be nonnegative")
    if args.instruction_budget and not args.compare:
        parser.error("--instruction-budget requires --compare")
    baseline = json.loads(args.compare.read_text()) if args.compare else None
    inventory, readings, table_digest = machine_inventory()
    machine_names = {op.name: op.machine for op in OPCODES if op.machine}
    report = dict(compiler_sha256=sha256(args.compiler), table_sha256=table_digest,
                  programs={}, machine=inventory, selection=[], cross_format=[])
    shapes = defaultdict(set)
    cases, report["base_corpus_sha256"] = corpus_cases()
    report["corpus_sha256"] = corpus_digest(cases)
    for name, files, options, refused in cases:
        paths = list(map(Path, files))
        policy = {**PER_PROGRAM_ENV["*"], **options}
        env = {**os.environ, **policy, "MESA_SHADER_CACHE_DISABLE": "true"}
        events = stage_events(args.compiler.resolve(), paths, env, refused, "--coverage-json")
        stages = [event for event in events if event["event"] == "result"]
        report["programs"][name] = {
            "inputs": {str(Path(f).relative_to(COMPILER_DIR)): sha256(f) for f in files},
            "policy": policy,
            "diagnostics": [e for e in events if e["event"] == "diagnostic"],
            "requests": [e for e in events if e["event"] == "request"],
            "results": stages,
            "phases": [e for e in events if e["event"] == "phase"],
        }
        for event in events:
            tag = event["event"]
            if tag == "request":
                witness = f"{name}:{event['stage']}"
                words = 0
            elif tag == "selection":
                shape = {k: v for k, v in event.items() if k != "event"}
                shapes[json.dumps(shape, sort_keys=True)].add(witness)
            elif tag == "selected":
                row = machine_names.get(event["op"])
                if row is not None:
                    inventory[row]["selected"].add(witness)
            elif tag == "packed":
                row, fmt = event["row"], event["format"]
                candidates = readings(event["lo"], event["hi"])
                intended = [n for f, n in candidates if f == fmt]
                if intended != [row] or event["pc"] != words:
                    raise ValueError(f"{witness} word {words}: {row} decodes as {intended}")
                inventory[row]["packed"].add(witness)
                if len(candidates) > 1:
                    report["cross_format"].append(dict(witness=witness, **event,
                                                       candidates=candidates))
                words += 1
            elif tag == "result" and words * 8 != event["code_size"]:
                raise ValueError(f"{witness}: word trace disagrees with packed length")
    report["selection"] = [dict(**json.loads(key), programs=sorted(shapes[key]))
                           for key in sorted(shapes)]
    for row in inventory.values():
        for axis in ("selected", "packed"):
            row[axis] = sorted(row[axis])
    stages = [stage for program in report["programs"].values() for stage in program["results"]]
    report["summary"] = {
        "programs": len(report["programs"]), "stages": len(stages),
        "refused_stages": sum(stage["status"] != 0 for stage in stages),
        "lane_coverage": {key: sum(s["lane_coverage"][key] for s in stages)
                          for key in ("passed", "invalid_ir", "witness", "unproven",
                                      "literal_limit", "state_limit", "oom")},
        "machine_rows": len(inventory),
        "registered_rows": sum(bool(row["lco_ops"]) for row in inventory.values()),
        "selected_rows": sum(bool(row["selected"]) for row in inventory.values()),
        "packed_rows": sum(bool(row["packed"]) for row in inventory.values()),
        "selector_shapes": len(shapes), "cross_format_words": len(report["cross_format"]),
        "code_bytes": sum(stage["code_size"] for stage in stages),
        "instructions": sum(stage["instructions"] for stage in stages),
        "checks": sum(stage["checks"] for stage in stages),
    }
    if baseline is not None:
        report["comparison"] = compare_stages(baseline, report, args.instruction_budget)
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    if baseline is not None and report["comparison"]["regressions"]:
        sys.exit("\n".join(report["comparison"]["regressions"]))


if __name__ == "__main__":
    main()
