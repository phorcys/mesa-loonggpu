#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Every pass's output has to be legal IR, and nothing may depend on
uninitialised memory.

MALLOC_PERTURB_ makes malloc hand back memory filled with a pattern, so any
field a pass forgot to initialise shows up as a value instead of as zero.  A
field that is never memset is a real bug class, and the check is cheap enough to
run on the whole corpus every time.

LCO_VALIDATE_PASSES runs the IR validator after each pass, so the check is not
only "the final program looks reasonable" but "every intermediate one did".
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
PATTERNS = ("invalid-ir", "validation failed", "LCO_DUMP_VALIDATION")
# A geometry shader is linked with its vertex stage, exactly as the corpus
# tests do: compiling it alone fails for reasons that have nothing to do
# with the IR a pass produced.
STAGES = {".vert": 0, ".geom": 1, ".frag": 2, ".comp": 3}


def programs():
    """One entry per program, with the stage order the linker wants."""
    grouped = {}
    compute = {}
    for name in sorted(os.listdir(CORPUS)):
        stem, extension = os.path.splitext(name)
        if extension == ".comp":
            # A compute program shares its stem with a graphics one in this
            # corpus (basic.vert and basic.comp are different programs), so it
            # is its own entry instead of a stage of the graphics program.
            compute[stem] = [os.path.join(CORPUS, name)]
        elif extension in STAGES:
            grouped.setdefault(stem, []).append((STAGES[extension], name))
    entries = [(stem, [os.path.join(CORPUS, name)
                     for _, name in sorted(files)])
                for stem, files in sorted(grouped.items())]
    entries += [("%s.comp" % stem, paths)
                for stem, paths in sorted(compute.items())]
    return entries


def main():
    if len(sys.argv) < 2:
        print("usage: test_pass_validation.py <lco_glsl_compile>", file=sys.stderr)
        return 2
    compiler = sys.argv[1]
    env = dict(os.environ)
    env["MALLOC_PERTURB_"] = "86"
    env["LCO_VALIDATE_PASSES"] = "1"
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    # Corpus programs with more than one storage buffer need the descriptor
    # table sized for them, or the compile fails on the root offset before any
    # pass runs.  The same switch the metrics harness sets.
    env["LCO_SSBO_SLOTS"] = "1"

    failures = []
    programs_list = programs()
    for name, paths in programs_list:
        result = subprocess.run([compiler] + paths, capture_output=True,
                                text=True, env=env, timeout=300)
        output = result.stdout + result.stderr
        if result.returncode != 0:
            tail = " | ".join(output.strip().splitlines()[-2:])
            failures.append("%s: exit %d: %s" % (name, result.returncode, tail))
            continue
        for pattern in PATTERNS:
            if pattern in output:
                failures.append("%s: %s" % (name, pattern))
                break
    if failures:
        for failure in failures:
            print("pass validation: " + failure, file=sys.stderr)
        return 1
    print("pass validation ok: %d programs" % len(programs_list))
    return 0


if __name__ == "__main__":
    sys.exit(main())
