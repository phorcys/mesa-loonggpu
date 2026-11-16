#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Check direct compilation and indexed or whole-file replay of a NIR capture."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compile_results import STAGES, SUCCESS, packed_product


def compile_records(command, shaders, env=None):
    run = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
    if run.returncode:
        sys.exit(f"{command} exited {run.returncode}\n{run.stderr}")

    events = [json.loads(line) for line in run.stdout.splitlines()]
    requests = [event for event in events if event["event"] == "request"]
    results = [event for event in events if event["event"] == "result"]
    if len(requests) != len(shaders) or len(results) != len(shaders):
        sys.exit(f"{command} returned {len(requests)} requests and {len(results)} results "
                 f"for {len(shaders)} shaders")

    records = []
    for shader, request, result in zip(shaders, requests, results):
        stage = STAGES[shader.suffix]
        if (request["stage"] != stage or result["stage"] != stage or
                result["status"] != SUCCESS or not request["nir_blake3"] or
                not result["code_blake3"] or result["code_size"] <= 0):
            sys.exit(f"{shader} has an incomplete compile\n{request}\n{result}")
        records.append((request["nir_blake3"], packed_product(result)))
    return records


def expect_refusal(command):
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if run.returncode != 2:
        sys.exit(f"{command} expected a refusal, got {run.returncode}")


def main(glsl, replay, shaders):
    with tempfile.TemporaryDirectory() as work:
        capture = Path(work) / "stages.bin"
        expected = []
        record_env = dict(os.environ, LCO_DUMP_NIR_BIN=str(capture))
        for shader in shaders:
            # Capture a different descriptor ABI in one record. Replay only
            # receives the file, including when several conventions are mixed.
            env = record_env.copy()
            if shader.name == "basic.comp":
                env["LCO_SSBO_SLOTS"] = "1"
            command = [glsl, "--stats-json", shader]
            direct = compile_records(command, [shader], {k: v for k, v in env.items()
                                                       if k != "LCO_DUMP_NIR_BIN"})
            recorded = compile_records(command, [shader], env)
            if recorded != direct:
                sys.exit(f"recording {shader} changed the compile input or product")
            expected.extend(direct)

        replay_all = [replay, "--stats-json", capture]
        if compile_records(replay_all, shaders) != expected:
            sys.exit("whole-file replay changed the input, products or record order")
        for index, shader in enumerate(shaders):
            if compile_records([*replay_all, str(index)], [shader]) != [expected[index]]:
                sys.exit(f"replay of record {index} did not reproduce {shader}")
        expect_refusal([*replay_all, str(len(shaders))])

        data = capture.read_bytes()
        capture.write_bytes(data[:-1])
        expect_refusal(replay_all)
        capture.write_bytes(b"?" + data[1:])
        expect_refusal(replay_all)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit("usage: nir_replay_check.py <glsl_tool> <nir_tool> <shader...>")
    main(sys.argv[1], sys.argv[2], list(map(Path, sys.argv[3:])))
