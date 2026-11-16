# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Observe the packed output of each requested GLSL stage."""

import json
import subprocess

# mesa_shader_stage and enum lco_status values in the compiler's JSON stream.
SUCCESS, UNSUPPORTED = 0, 3
STAGES = {".vert": 0, ".geom": 3, ".frag": 4, ".comp": 5}


def packed_product(stage):
    return {key: stage[key] for key in ("code_blake3", "code_size", "sgpr", "vgpr",
                                        "shared_bytes", "scratch_bytes_per_invocation")}


def stage_events(compiler, paths, env, refused=None, option="--stats-json"):
    refused = refused or {}
    run = subprocess.run([compiler, option, *paths], env=env,
                         capture_output=True, text=True, timeout=120)
    events = [json.loads(line) for line in run.stdout.splitlines()]
    stages = [event for event in events if event["event"] == "result"]
    if run.returncode != int(bool(refused)) or len(stages) != len(paths):
        raise RuntimeError(f"{paths} exited {run.returncode} with {len(stages)} stage results\n"
                           f"{run.stderr[-2000:]}")
    for path, stage in zip(paths, stages):
        failure = refused.get(path.suffix)
        digest = stage["code_blake3"]
        if (stage["stage"] != STAGES[path.suffix] or
                stage["failure_name"] != (failure or "none") or
                stage["status"] != (UNSUPPORTED if failure else SUCCESS) or
                bool(digest) == bool(failure)):
            raise RuntimeError(f"{path} expected {failure or 'success'}, got {stage}\n"
                               f"{run.stderr[-2000:]}")
    return events


def compile_glsl(compiler, paths, env, refused=None):
    results = (e for e in stage_events(compiler, paths, env, refused) if e["event"] == "result")
    return {path.suffix: packed_product(stage) for path, stage in zip(paths, results)
            if stage["status"] == SUCCESS}
