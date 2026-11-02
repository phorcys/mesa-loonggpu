#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""The spill policy, applied to a shader that cannot fit the register file.

pressure_spill.comp is built so that the choice of victim decides the cost: one
accumulator read once per element, and a long chain of values each read once,
all live together at the final store.  Parking the accumulator looks cheapest by
read count and frees nothing; parking the value that ends last ignores the cost.
The chain values are the ones worth parking, and this test is where that shows.

The numbers below are the current ones with a margin, so a change that makes
the spill pick worse fails here instead of only in a profile.  They are not a
target: if a change makes the shader smaller, tighten them.
"""

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "corpus")

# The baseline for pressure_spill.comp: 1929
# instructions, 144 reloads, 235 VGPRs, 2304 bytes of shared memory.  The
# margins are small on purpose - a regression should fail here, not be
# discovered in a profile - but not zero, so an unrelated instruction being
# added elsewhere does not fail the spill test.
MAX_INSTRUCTIONS = 1960
MAX_RELOADS = 150
MAX_VGPRS = 235
# The bytes the spill reserves in shared memory.  Without this the test could
# be satisfied by parking more values: more reloads traded for less code is
# the opposite of the improvement being guarded.
MAX_SHARED = 2350


def main():
    if len(sys.argv) < 2:
        print("usage: test_spill_budget.py <lco_glsl_compile>", file=sys.stderr)
        return 2
    compiler = sys.argv[1]
    shader = os.path.join(CORPUS, "pressure_spill.comp")
    env = dict(os.environ)
    env["LCO_IR_SPILL_STATS"] = "1"
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    result = subprocess.run([compiler, shader], capture_output=True, text=True,
                            env=env, timeout=300)
    output = result.stdout + result.stderr
    if result.returncode != 0 or "ok (" not in output:
        print("pressure_spill.comp did not compile:\n" + output[-2000:],
              file=sys.stderr)
        return 1
    match = re.search(r"ok \((\d+) instructions, (\d+) SGPR, (\d+) VGPR\)",
                      output)
    if not match:
        print("could not read the compile result:\n" + output[-2000:],
              file=sys.stderr)
        return 1
    instructions = int(match.group(1))
    vgprs = int(match.group(3))
    reloads = sum(int(m) for m in re.findall(r"reloads=(\d+)", output))
    shared = [int(m) for m in re.findall(r"parked=\d+ slots=\d+ shared=(\d+)",
                                output)]
    shared = max(shared) if shared else 0

    problems = []
    if instructions > MAX_INSTRUCTIONS:
        problems.append("instructions %d > %d" % (instructions, MAX_INSTRUCTIONS))
    if reloads > MAX_RELOADS:
        problems.append("reloads %d > %d" % (reloads, MAX_RELOADS))
    if vgprs > MAX_VGPRS:
        problems.append("vgprs %d > %d" % (vgprs, MAX_VGPRS))
    if shared > MAX_SHARED:
        problems.append("shared %d > %d" % (shared, MAX_SHARED))
    if problems:
        print("spill budget: " + ", ".join(problems), file=sys.stderr)
        return 1
    print("spill budget ok: %d instructions, %d reloads, %d VGPRs, "
          "%d bytes shared"
          % (instructions, reloads, vgprs, shared))
    return 0


if __name__ == "__main__":
    sys.exit(main())
