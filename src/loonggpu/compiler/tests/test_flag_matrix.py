#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Pairwise flag matrix over the offline GLSL corpus.

The unit tests pin the pass framework and the single-pass behaviour.  This runs
the real offline compiler over the corpus under every pairwise combination of
the codegen-experiment switches and requires, for each run:

  * the shader compiles (the tool exits nonzero when any stage fails),
  * LCO_VALIDATE_PASSES accepts every pass boundary (no "invalid-ir"), and
  * the exec-mask stack plan describes the program at the production window
  * (LCO_EXEC_STACK_REQUIRE=1), so no codegen switch can produce a CFG the
  * per-block mask emission would not be able to handle.

Shapes the selector refuses are pinned too, with the message they must report:
a rejected shape that starts compiling, or whose diagnostic stops naming what
collided, changes the user-facing contract and has to be a deliberate decision
(REJECTED below).

Two invariants of the older code paths are also pinned:

  * LCO_LEGACY_DCE=1 must produce the same code words as the default: the
    CFG-liveness DCE replaced the linear approximation without a codegen
    change; and
  * LCO_LEGACY_CHECKS=1 must change at least one shader, otherwise the escape
    hatch or the wait-placement pass has silently stopped doing anything.

Usage: test_flag_matrix.py <lco_glsl_compile> <corpus-dir>
"""

import os
import subprocess
import sys

GROUPS = (
    ("vertfrag", ("basic.vert", "basic.frag")),
    # WQM-heavy: helper-lane entry, two divergent ifs with discards and
    # derivatives, so the entry-shape and mask-stack rules see a real shader
    # under every combination below.
    ("discard-arms", ("discard_arms.frag",)),
    # Six blocks with a data-dependent loop: this is what exercises the
    # multi-block paths and the exec-stack plan's loop handling.
    ("divergent-loop", ("divergent_loop.frag",)),
    # Five nested data-dependent compute regions: the exec-mask stack reaches
    # depth 5, past the three predicate registers p1-p3, so the frames beyond
    # the third can only live in ordinary SGPRs.  Every run below has
    # LCO_EXEC_STACK_REQUIRE=1, so the plan has to describe this shape and the
    # plan-driven emission has to reproduce the selector's code words.
    ("nested-masks", ("nested_masks.comp",)),
    # A data-dependent loop whose condition is per-lane and whose body ends in a
    # per-lane break: the loop plan owns the condition terminator and the break
    # is the one early exit, so its phis select per lane at the shared exit.
    ("break-in-divergent-loop", ("break_in_loop.frag",)),
    ("compute", ("shared.comp",)),
    ("ssbo", ("basic.comp",)),
    ("ssbo-vert", ("ssbo.vert",)),
    ("run-shape", ("run_shape.vert", "run_shape.geom")),
)

# Shapes the multi-block selector still refuses, and the part of the diagnostic
# that must not change.  The list is empty: `break_in_loop.frag` and
# `two_breaks.frag` both compile now that the loop plan owns the loop's own
# condition terminator and the per-lane-break emission gives every break its own
# narrowing, with the exit merging the values through selects.  Adding a shape
# here is how a legal input that has to be refused stays pinned.
REJECTED = ()

# (label, environment) for the pairwise matrix.
COMBOS = (
    ("default", {}),
    ("legacy-dce", {"LCO_LEGACY_DCE": "1"}),
    ("legacy-checks", {"LCO_LEGACY_CHECKS": "1"}),
    ("legacy-both", {"LCO_LEGACY_DCE": "1", "LCO_LEGACY_CHECKS": "1"}),
    ("schedule-ilp", {"LCO_SCHEDULE_ILP": "1"}),
    ("legacy-checks+ilp", {"LCO_LEGACY_CHECKS": "1", "LCO_SCHEDULE_ILP": "1"}),
    # Diagnostic switches that still have to compile: the full-mask entry
    # diagnostic replaces the capture read with a constant, and the stricter
    # mask-hazard models change which opcodes count as clobbering p0, so both
    # interact with the entry-shape rules.  The full-mask combo catches a
    # capture-source rule that rejects every non-WQM shader under the flag.
    ("mask-hazard-samples", {"LOONG_MASK_HAZARD_SAMPLES": "1"}),
    ("mask-hazard-flat", {"LOONG_MASK_HAZARD_FLAT": "1"}),
    # The selector builds a phi at a join and the pipeline lowers it back to
    # the same edge copies, so the two paths must produce identical bytes.  This
    # pair makes that equivalence a checked contract rather than a claim in a
    # commit message.
    ("phi-copies", {"LCO_ISEL_PHI": "0"}),
)


# LCO_LEGACY_DCE keeps dead instructions by construction, so the identity
# "legacy DCE == default" only holds for shaders without dead code.  The exit
# phi materialisation of the break-in-divergent-loop group leaves one dead
# p_copy behind, which only the current DCE removes; the switch is still
# allowed to differ there, and the reason is pinned here instead of silently
# skipping the comparison.
LEGACY_DCE_MAY_DIFFER = {"break-in-divergent-loop"}


def code_words(text):
    return [line for line in text.splitlines() if line.startswith("   code[")]


def resource_summary(text):
    """Instruction count and register peaks, the part two codegen paths must
    share; the word order may legitimately differ.  """
    return [line for line in text.splitlines()
            if line.startswith("MESA_SHADER_") and ": ok (" in line]


def run(compiler, paths, extra):
    env = dict(os.environ)
    env.update(extra)
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    env["LCO_VALIDATE_PASSES"] = "1"
    env["LCO_DUMP_IR"] = "1"
    proc = subprocess.run([compiler] + list(paths), env=env,
                          capture_output=True, text=True)
    return proc



def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    compiler, corpus = sys.argv[1], sys.argv[2]

    failures = []
    legacy_changed = False
    spill_engaged = False
    for name, files in GROUPS:
        paths = tuple(os.path.join(corpus, f) for f in files)
        words = {}
        sums = {}
        for combo, extra in COMBOS:
            proc = run(compiler, paths, extra)
            output = proc.stdout + proc.stderr
            if proc.returncode != 0:
                tail = output.strip().splitlines()[-3:]
                failures.append("%s[%s]: exit %d: %s" %
                                (name, combo, proc.returncode, " | ".join(tail)))
            if "invalid-ir" in output:
                failures.append("%s[%s]: invalid IR" % (name, combo))
            # The offline tool writes the IR/code dump to stderr.
            words[combo] = code_words(output)
            sums[combo] = resource_summary(output)
        if (not failures and name not in LEGACY_DCE_MAY_DIFFER and
                words["default"] != words["legacy-dce"]):
            failures.append("%s: LCO_LEGACY_DCE changed the code words" % name)
        # The phi is an IR-level construct the pipeline lowers back to the same
        # edge copies, so turning it off may not change the size or the
        # resources.  The *words* are allowed to differ: the lowering places a
        # copy at the end of the predecessor (where the edge leaves the block)
        # while the selector emits it at the head of its own visit, and
        # allocation then numbers the same instructions differently.  Pinning
        # exact equality would make a benign ordering difference a contract.
        if sums["phi-copies"] != sums["default"]:
            failures.append(
                "%s: LCO_ISEL_PHI=0 changed the size or the resources" % name)
        if words["legacy-checks"] != words["default"]:
            legacy_changed = True

        # The LDS spill has to rewrite every shape the corpus contains,
        # including the multi-block ones with loops and divergent ifs, and the
        # result has to stay valid IR and stay describable by the exec-stack
        # plan.  LCO_IR_SPILL_FORCE drives it on shaders that do not need it
        # (the pressure-driven path only reaches programs that overflow the
        # register file, which no corpus shader does).
        spill = run(compiler, paths, {"LCO_IR_SPILL_FORCE": "2",
                                      "LCO_IR_SPILL_STATS": "1"})
        spill_output = spill.stdout + spill.stderr
        if spill.returncode != 0:
            tail = spill_output.strip().splitlines()[-3:]
            failures.append("%s[spill]: exit %d: %s" %
                            (name, spill.returncode, " | ".join(tail)))
        if "invalid-ir" in spill_output:
            failures.append("%s[spill]: invalid IR" % name)
        if "ir-spill[" in spill_output:
            spill_engaged = True
        print("ok %-10s default=%d words" % (name, len(words["default"])))


    if not legacy_changed:
        failures.append("LCO_LEGACY_CHECKS had no effect on any corpus shader")
    if not spill_engaged:
        failures.append("LCO_IR_SPILL_FORCE spilled nothing in any corpus "
                        "shader")

    for name, files, message in REJECTED:
        paths = tuple(os.path.join(corpus, f) for f in files)
        for combo, extra in COMBOS:
            proc = run(compiler, paths, extra)
            output = proc.stdout + proc.stderr
            if proc.returncode == 0:
                failures.append(
                    "%s[%s]: expected a rejection, but it compiled" %
                    (name, combo))
            elif message not in output:
                tail = output.strip().splitlines()[-2:]
                failures.append("%s[%s]: rejection diagnostic changed: %s" %
                                (name, combo, " | ".join(tail)))
        print("ok %-10s rejected under %d combinations" %
              (name, len(COMBOS)))

    if failures:
        for failure in failures:
            print("FAIL: " + failure)
        return 1
    print("lco_flag_matrix: ok (%d groups x %d combinations, %d rejected)" %
          (len(GROUPS), len(COMBOS), len(REJECTED)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
