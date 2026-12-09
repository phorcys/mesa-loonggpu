#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare cold glLinkProgram and vkCreateGraphicsPipelines samples by linked request."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys


def indexed_samples(label, run, signatures, rounds, problems):
    indexed = {}
    seen = set()
    for sample in run["samples"]:
        name, index = sample["request"], sample["round"]
        key = (name, index)
        if name not in signatures or type(index) is not int or not 0 <= index < rounds:
            problems.append(f"{label}: unexpected sample {key}")
            continue
        if key in seen:
            problems.append(f"{label}: duplicate sample {key}")
            indexed.pop(key, None)
            continue
        seen.add(key)
        if sample["status"] != "ok":
            problems.append(f"{label}: {key} {sample['status']}: {sample.get('reason', '')}")
        elif sample.get("signature") != signatures[name]:
            problems.append(f"{label}: {key} changed linked request")
        elif any(type(sample.get(field)) is not int or sample[field] <= 0
                 for field in ("cpu_ns", "wall_ns")):
            problems.append(f"{label}: {key} invalid timing")
        else:
            indexed[key] = sample
    for name in signatures:
        missing = [i for i in range(rounds) if (name, i) not in seen]
        if missing:
            problems.append(f"{label}: {name} missing rounds {missing}")
    return indexed


def distribution(values):
    values = sorted(values)
    return {"p50": median(values), "p95": values[math.ceil(len(values) * 0.95) - 1]}


def compare(base, candidate, manifest):
    raw = manifest.read_bytes()
    corpus = json.loads(raw)
    signatures = {}
    for app in ("glmark2", "vkmark"):
        for name, program in corpus[app]["programs"].items():
            fields = ["vertex_sha256", "fragment_sha256"]
            if app == "vkmark":
                fields.append("state_sha256")
            signatures[f"{app}/{name}"] = [program[f] for f in fields]

    problems = []
    rounds = base["rounds"]
    if type(rounds) is not int or rounds < 1:
        raise ValueError("baseline needs a positive round count")
    for label, run in (("baseline", base), ("candidate", candidate)):
        if run["corpus_sha256"] != hashlib.sha256(raw).hexdigest():
            problems.append(f"{label}: corpus identity changed")
        if run["protocol"] != "cold-api-cpu-wall-v1" or run["shader_cache"] != "disabled":
            problems.append(f"{label}: incompatible timing protocol or cache mode")
    for field in ("rounds", "host", "kernel", "cpu", "governor",
                  "gl_worker_sha256", "vk_worker_sha256", "vk_observer_sha256"):
        if base[field] != candidate[field]:
            problems.append(f"different {field}")

    comparable_protocol = not problems
    before = indexed_samples("baseline", base, signatures, rounds, problems)
    after = indexed_samples("candidate", candidate, signatures, rounds, problems)
    requests = {}
    for name in signatures:
        keys = [(name, i) for i in range(rounds) if (name, i) in before and (name, i) in after]
        row = {"pairs": len(keys)}
        # An incomplete request has no comparable tail. Keep its samples in the input.
        if comparable_protocol and len(keys) == rounds:
            for field in ("cpu_ns", "wall_ns"):
                a = [before[k][field] for k in keys]
                b = [after[k][field] for k in keys]
                row[field] = {"baseline": distribution(a), "candidate": distribution(b),
                              "paired_delta": distribution([y - x for x, y in zip(a, b)])}
        requests[name] = row
    identity = ("host", "kernel", "cpu", "governor", "gl_driver_sha256", "vk_driver_sha256",
                "gl_worker_sha256", "vk_worker_sha256", "vk_observer_sha256")
    return {"problems": problems, "requests": requests,
            "baseline": {field: base[field] for field in identity},
            "candidate": {field: candidate[field] for field in identity},
            "corpus_sha256": hashlib.sha256(raw).hexdigest(), "rounds": rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        result = compare(json.loads(args.baseline.read_bytes()),
                         json.loads(args.candidate.read_bytes()),
                         Path(__file__).with_name("lg200-application-corpus.json"))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"invalid timing artifact: {exc}\n")
    print(json.dumps(result, indent=2))
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
