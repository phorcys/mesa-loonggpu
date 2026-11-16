#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Check the effects of compiler options on binaries and launch resources."""
import os
import re
from pathlib import Path
import subprocess
import sys

from compile_results import compile_glsl, packed_product, stage_events

GROUPS = (
    ("basic.vert", "basic.frag"),
    ("discard_arms.frag",),
    ("divergent_loop.frag",),
    ("nested_masks.comp",),
    ("break_in_loop.frag",),
    ("shared.comp",),
    ("basic.comp",),
    ("ssbo.vert",),
    ("run_shape.vert", "run_shape.geom"),
    ("gs_layer.vert", "gs_layer.geom"),
    ("gs_static.vert", "gs_static.geom"),
)


def check_legacy_switches(compiler, corpus, inherited):
    # These comparisons use the same allocator and scheduler on every run,
    # including when invoked by the DAG suite.
    switches = ("LCO_DAG_SCHEDULE",
                "LCO_DEBUG", "LCO_DUMP", "LCO_DUMP_MASK_MODEL", "LOONGVK_TRACE_GSFWD")
    env = {key: value for key, value in inherited.items() if key not in switches}

    def compile_with(shader, options):
        events = stage_events(compiler, [corpus / shader], {**env, **options})
        request, = [e for e in events if e["event"] == "request"]
        result, = [e for e in events if e["event"] == "result"]
        return request["codegen_fingerprint"], packed_product(result)

    baseline = compile_with("basic.frag", {})
    off = compile_with("basic.frag", {"LCO_DAG_SCHEDULE": "0"})
    if baseline[0] == off[0]:
        sys.exit("turning off DAG scheduling did not change the shader cache key")
    if compile_with("basic.frag", {"LCO_DAG_SCHEDULE": "1"}) != baseline:
        sys.exit("DAG scheduling is not the default")

    if compile_with("basic.frag", {"LOONGVK_TRACE_GSFWD": "true"}) != baseline:
        sys.exit("the host GS trace changed the shader cache key or packed product")

    baseline = compile_with("nested_masks.comp", {})
    aliases = ({}, {"LCO_DUMP_MASK_MODEL": "1"}, {"LCO_DEBUG": "LCO_DUMP_MASK_MODEL"},
               {"LCO_DUMP": "mask-model"})
    for options in aliases:
        if compile_with("nested_masks.comp", options) != baseline:
            sys.exit(f"mask diagnostics changed the key or packed product: {options}")
        run = subprocess.run([compiler, corpus / "nested_masks.comp"], env={**env, **options},
                             capture_output=True, text=True, check=True, timeout=60)
        if ("mask-model: verified predicate operands" in run.stderr) != bool(options):
            sys.exit(f"missing or unexpected mask diagnostic: {options}")


def check_validation_tiers(compiler, corpus, inherited):
    flags = {"LCO_VALIDATE_PASSES", "LCO_VALIDATE_FAST", "LCO_VALIDATE_FULL",
             "LCO_VALIDATE_DOMINANCE"}
    env = {key: value for key, value in inherited.items() if key not in flags}

    def observed(options):
        events = stage_events(compiler, [corpus / "mask_depth40.comp"], {**env, **options})
        result, = [event for event in events if event["event"] == "result"]
        return (result["fast_validations"], result["full_validations"],
                result["dominance_validations"], packed_product(result))

    fast, contracts, total, product = observed({"LCO_VALIDATE_FAST": "1"})
    if fast == 0 or contracts == 0 or fast + contracts != total:
        sys.exit("fast validation must visit intermediate and contract boundaries")
    for full in ({"LCO_VALIDATE_FULL": "1"}, {"LCO_VALIDATE_PASSES": "1"}):
        if observed({"LCO_VALIDATE_FAST": "1", **full}) != (0, total, total, product):
            sys.exit(f"explicit full pass validation lost precedence: {full}")
    if observed({"LCO_VALIDATE_FAST": "1", "LCO_VALIDATE_DOMINANCE": "0"}) != (
            fast, contracts, 0, product):
        sys.exit("disabling dominance changed the structural checks or packed result")
    if observed({"LCO_VALIDATE_PASSES": "0"}) != (0, contracts, contracts, product):
        sys.exit("contract-only validation did not preserve the full contract checks")


def check_retired_flags():
    compiler = Path(__file__).resolve().parents[1]
    names = re.findall(r"LCO_RETIRED\((\w+)\)", (compiler / "lco_retired_flags.def").read_text())
    retired = re.compile(r"\b(?:" + "|".join(names) + r")\b")
    for root in (compiler / "tests", compiler.parent / "vulkan/tests", compiler.parent / "ci"):
        for path in root.rglob("*"):
            if path.suffix in {".c", ".h", ".sh", ".py", ".yml", ".yaml"}:
                for line, source in enumerate(path.read_text().splitlines(), 1):
                    if match := retired.search(source):
                        sys.exit(f"{path}:{line}: retired compiler setting {match.group()}")


def main(compiler, corpus):
    check_retired_flags()
    env = dict(os.environ, MESA_SHADER_CACHE_DISABLE="true", LCO_SSBO_SLOTS="1")
    check_legacy_switches(compiler, corpus, env)
    check_validation_tiers(compiler, corpus, env)
    validated = dict(env, LCO_VALIDATE_PASSES="1")
    for group in GROUPS:
        paths = [corpus / shader for shader in group]
        default = compile_glsl(compiler, paths, env)
        for options in ({"LCO_RA_VERIFY": "2"}, {"LCO_RA_VERIFY": "values"},
                        {"LCO_VALIDATE_FULL": "1"},
                        {"LCO_VALIDATE_DOMINANCE": "1"}):
            checked = compile_glsl(compiler, paths, {**validated, **options})
            if default != checked:
                sys.exit(f"{group} binary changed with validation {options}")

    # No user shared or private arrays. A forced spill has to reserve the
    # selected backing store in the launch information consumed by the driver.
    pressure = [corpus / "mask_depth40.comp"]
    for flag, resource in (("LCO_IR_SPILL_FORCE", "shared_bytes"),
                           ("LOONGVK_PROBE_FORCE_SCRATCH_SPILL", "scratch_bytes_per_invocation")):
        product = compile_glsl(compiler, pressure, {**validated, flag: "1"})[".comp"]
        if product[resource] <= 0:
            sys.exit(f"{flag} produced code without reserving its spill storage ({resource})")

    for stem in ("gs_static", "gs_layer"):
        paths = [corpus / f"{stem}.vert", corpus / f"{stem}.geom"]
        compile_glsl(compiler, paths, dict(validated, LOONG_GS_NO_PREFIX="1"))

    # Diagnostic options are excluded from the cache identity. Compare the
    # products for every switch the compiler classifies as diagnostic.
    dump = subprocess.run([compiler, corpus / "basic.vert"], env=dict(env, LCO_DUMP_FLAGS="1"),
                          capture_output=True, text=True, check=True, timeout=60)
    flags, = [line.partition(":")[2].split() for line in (dump.stdout + dump.stderr).splitlines()
              if line.strip().startswith("diagnostic:")]
    if not flags:
        sys.exit("no diagnostic options found for the binary comparison")
    for shader in ("basic.vert", "shared.comp"):
        paths = [corpus / shader]
        baseline = compile_glsl(compiler, paths, env)
        for flag in flags:
            if compile_glsl(compiler, paths, {**env, flag: "1"}) != baseline:
                sys.exit(f"{flag} changed the binary for {shader}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
