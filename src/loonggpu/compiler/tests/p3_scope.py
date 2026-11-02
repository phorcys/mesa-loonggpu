#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""How much work the two lowering items have in the corpus.

One wants the selector to leave constants alone so the packer can encode them
inline; the other wants find_lsb selected as v_ctz_u32 plus a zero fix instead
of the NIR expansion.  Before changing either, count what they touch:

  * v_mov_imm_b32 instructions in the final code whose result is read exactly
    once, by a vector ALU instruction - the ones the first item can delete
    outright;
  * programs that use findLSB at all - the ones the second item changes.

It also prints where each program's instructions are (check / move / memory /
scalar / vector / control), because the 8191-instruction admission gate is a
count: the category that carries the count is what has to shrink.

Usage: p3_scope.py [--build build-ngl]
"""

import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
COMPILER = os.path.dirname(HERE)
MESA = os.path.abspath(os.path.join(COMPILER, "..", "..", ".."))
CORPUS = os.path.join(HERE, "corpus")


def programs():
    """Every corpus file on its own.

    The corpus holds the same base name in several stages (basic.comp,
    basic.frag, basic.vert); compiling them as one invocation makes the front
    end reject the set, so each one is compiled on its own.  Otherwise a base
    name reports an empty row instead of three.
    """
    for name in sorted(os.listdir(CORPUS)):
        if os.path.splitext(name)[1] not in (".comp", ".frag", ".vert"):
            continue
        yield name, [os.path.join(CORPUS, name)]


def count(ir):
    """(constant moves, moves read once by a vector ALU op) in a dump."""
    lines = ir.splitlines()
    moves = []
    for i, line in enumerate(lines):
        match = re.match(r"\s*(\S+) = v_mov_imm_b32 ", line)
        if match:
            moves.append((match.group(1), i))
    single_use = 0
    for register, index in moves:
        pattern = re.compile(r"(?<![\w%])" + re.escape(register) + r"\b")
        uses = [line for line in lines[index + 1:] if pattern.search(line)]
        if len(uses) == 1 and re.search(r"= v_[a-z]", uses[0]):
            single_use += 1
    return len(moves), single_use


def breakdown(ir):
    """Instruction categories in a final-code dump.

    The 8191-instruction admission gate is what makes a big shader fail to
    compile, so the question is "which category is big", not "which single
    instruction can go".  Constants, copies and checks are the three candidates;
    the scalar/vector split says whether a change can affect the SGPR or the
    VGPR file.
    """
    counts = {"check": 0, "move": 0, "memory": 0, "scalar": 0, "vector": 0,
              "control": 0}
    total = 0
    for line in ir.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "BB", "---")):
            continue
        fields = stripped.split()
        if fields[0].startswith("asm["):
            if len(fields) < 2:
                continue
            mnemonic = fields[1]
        elif "=" in stripped:
            mnemonic = stripped.split("=", 1)[1].strip().split()[0]
        else:
            mnemonic = fields[0]
        if not re.match(r"[a-z][a-z0-9_]*$", mnemonic):
            continue
        total += 1
        if mnemonic == "check":
            counts["check"] += 1
        elif mnemonic.startswith(("load_", "store_")):
            counts["memory"] += 1
        elif mnemonic in ("czb", "branch", "branch_if", "jump", "endpgm",
                          "exit", "nop", "barrier", "waitcnt"):
            counts["control"] += 1
        elif mnemonic.startswith("v_"):
            counts["vector"] += 1
            if "mov" in mnemonic and ("imm" in mnemonic or
                                      mnemonic.startswith("v_mov_b32")):
                counts["move"] += 1
        elif mnemonic.startswith("s_"):
            counts["scalar"] += 1
            if "mov" in mnemonic and "imm" in mnemonic:
                counts["move"] += 1
    return total, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", default="build-ngl")
    args = parser.parse_args()
    compiler = os.path.join(MESA, args.build, "src", "loonggpu", "compiler",
                            "lco_glsl_compile")
    if not os.path.exists(compiler):
        print("p3 scope: no compiler at %s" % compiler, file=sys.stderr)
        return 1

    total_moves = total_single = 0
    find_lsb = []
    rows = []
    environment = dict(os.environ)
    environment.update({"MESA_SHADER_CACHE_DISABLE": "true",
                        "LCO_SSBO_SLOTS": "1",
                        "LCO_DUMP_PASS_IR": "layout"})
    for name, files in programs():
        source = open(files[0], encoding="utf-8", errors="replace").read()
        if re.search(r"\bfindLSB\b|\bfind_lsb\b", source):
            find_lsb.append(name)
        finished = subprocess.run([compiler] + files, env=environment,
                                  capture_output=True, text=True, timeout=300)
        if finished.returncode != 0:
            # A partial dump would under-count silently; a file that does not
            # compile is a corpus problem, not a code-size measurement.
            print("p3 scope: %s does not compile" % name, file=sys.stderr)
            continue
        moves, single = count(finished.stderr)
        total_moves += moves
        total_single += single
        instructions, categories = breakdown(finished.stderr)
        rows.append((name, instructions, categories))

    print("constant materialisations in the final code: %u" % total_moves)
    print("of those read once by a vector ALU op (N25 can delete): %u"
          % total_single)
    print("programs using findLSB (N28 changes): %u%s"
          % (len(find_lsb), (": " + ", ".join(find_lsb)) if find_lsb else ""))

    # Where the instructions are, per program: the 8191 gate is a count, so the
    # category that carries the count is what has to shrink.
    print("\n%-16s %6s %6s %6s %6s %6s %6s %6s"
          % ("program", "instr", "check", "move", "mem", "scalar", "vector",
             "ctrl"))
    for name, instructions, categories in sorted(rows,
                                                 key=lambda row: -row[1]):
        print("%-16s %6u %6u %6u %6u %6u %6u %6u"
              % (name, instructions, categories["check"], categories["move"],
                 categories["memory"], categories["scalar"],
                 categories["vector"], categories["control"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
