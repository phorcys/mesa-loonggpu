#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""The five join/loop/break/discard shapes have to show a phi.

The acceptance is "the IR of five shaders - an if/else merge, a loop carried
value, break, continue and discard - shows a phi".  The phi exists only between
selection and the pipeline, because lower-phis is the *first* pass while
LCO_DUMP_PASS_IR dumps after a pass, so the compiler also dumps "--- select ---"
before the first pass, which is what this test reads.

A shape that stops needing a phi (because the optimiser learned to flatten it)
is a change worth seeing, so the expectation is per program: each listed shape
must report at least one p_phi, and the test names the file when it does not.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")
SHAPES = os.path.join(HERE, "shapes")

# shape name -> (file, extra environment, what the shape is)
SHAPES_EXPECTED = (
    ("if/else merge", os.path.join(SHAPES, "join_with_stores.comp"), {}, ),
    ("loop carried", os.path.join(CORPUS, "hailstone_xfb.vert"),
     {"LCO_XFB_VARYINGS": "1"}),
    ("break/continue", os.path.join(CORPUS, "two_breaks.frag"), {}),
    ("break", os.path.join(CORPUS, "break_in_loop.frag"), {}),
    ("discard", os.path.join(SHAPES, "discard_loop.frag"), {}),
    # The two shapes below are a merge reached through the fall-through edge (no
    # else arm) and a merge nested inside another merge.  They are NIR-level
    # shapes the real phi path has to handle, and no unit test covers them.
    ("fall-through merge", os.path.join(SHAPES, "fallthrough_merge.comp"), {}),
    ("nested merge", os.path.join(SHAPES, "nested_merge.comp"), {}),
)


def compile_and_count(compiler, path, extra):
    env = dict(os.environ)
    env.update({
        "MESA_SHADER_CACHE_DISABLE": "true",
        # Corpus programs with more than one storage buffer need the descriptor
        # table sized for them; the same switch every other harness sets.
        "LCO_SSBO_SLOTS": "1",
        "LCO_DUMP_PASS_IR": "select",
    })
    env.update(extra)
    finished = subprocess.run([compiler, path], env=env, capture_output=True,
                              text=True, timeout=300)
    phis = sum(1 for line in finished.stderr.splitlines() if "p_phi" in line)
    return finished.returncode, phis, finished.stderr


def main():
    if len(sys.argv) < 2:
        print("usage: test_phi_shapes.py <lco_glsl_compile>", file=sys.stderr)
        return 2
    compiler = sys.argv[1]
    failed = 0
    for name, path, extra in SHAPES_EXPECTED:
        code, phis, output = compile_and_count(compiler, path, extra)
        status = "ok" if code == 0 and phis > 0 else "FAIL"
        print("%-16s %-28s phis=%d  %s" % (name, os.path.basename(path), phis,
                                           status))
        if code != 0:
            failed += 1
            print("  compile failed with status %d:" % code, file=sys.stderr)
            for line in output.splitlines():
                if "error" in line or "invalid-ir" in line:
                    print("    " + line, file=sys.stderr)
        elif phis == 0:
            failed += 1
            print("  no phi in the selected IR: the shape lost its join",
                  file=sys.stderr)
    if failed:
        print("%d shape(s) lost their phi" % failed, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
