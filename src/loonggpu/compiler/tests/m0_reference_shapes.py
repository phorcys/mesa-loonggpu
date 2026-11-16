# SPDX-License-Identifier: MIT
"""Compare the 20 hand-written compute shapes with independent invocation results."""
from pathlib import Path
import os
import subprocess
import sys

from m0_guarded_breaks import check_guarded_breaks

PAIRS = ("if_else", "early_exit", "nested_if", "never_break", "per_lane_break",
         "tail_break", "two_breaks", "uniform_break")
SINGLES = ("nested_merge", "fallthrough_merge", "join_with_stores", "self_loop_continue")


def expected(shape, lane):
    words = [(37 * i) % 213 if i < 64 else 0xa5a5a5a5 for i in range(128)]
    x, y = lane % 8, lane // 8
    acc = 16 * x + y
    v = words[lane]
    if shape == "if_else":
        words[lane] = (0x104000 | (acc + 1)) if acc > 60 else (0x208000 | (acc + 2))
    elif shape == "early_exit":
        words[lane] = 0x776655 if acc > 60 else 0x302010
    elif shape == "nested_if":
        words[lane] = 0x312111 if acc > 90 else 0x322212 if acc > 40 else 0x332313
    elif shape == "nested_merge":
        if v > 3:
            words[lane + (1 if v > 9 else 2)] = v
            r = 2 * v if v > 9 else v + 5
        else:
            words[lane + 3] = v
            r = v ^ 0x55
        words[lane + 64] = r
    elif shape in ("fallthrough_merge", "join_with_stores"):
        if v > 10:
            words[lane], r = v + 1, 3 * v
        elif shape == "join_with_stores":
            words[lane], r = (v - 1) & 0xffffffff, v + 7
        else:
            r = v
        words[lane + 64] = r
    elif shape == "self_loop_continue":
        words[lane + 64] = sum(words[lane + i] for i in range(0, v & 7, 2)) & 0xffffffff
    else:
        for i in range(3 + (x & 3) + (y & 1)):
            if shape == "uniform_break" and i == 1:
                break
            acc = 5 * acc + 3
            if shape == "per_lane_break":
                if acc > 300:
                    break
                acc ^= 0x5a
            if shape == "tail_break" and acc > 250:
                break
            if shape == "two_breaks":
                if acc > 500:
                    break
                acc ^= 0x33
                if acc < 40 and x % 2 == 0:
                    break
                acc += 7
        words[lane] = acc
    return words


def main(binary):
    directory = Path(__file__).with_name("shapes")
    cases = {*SINGLES, *PAIRS, *(f"{s}_ref" for s in PAIRS)}
    if {p.stem for p in directory.glob("*.comp")} != cases:
        raise ValueError("hand-written compute shape set differs")
    for case in sorted(cases):
        run = subprocess.run([binary, "--replay-compute-shape", directory / f"{case}.comp"],
                             env=dict(os.environ, LCO_SSBO_SLOTS="1"), check=True,
                             text=True, stdout=subprocess.PIPE, timeout=30)
        lines = run.stdout.splitlines()
        if len(lines) != 64:
            raise ValueError(f"{case}: incomplete replay")
        for lane, row in enumerate(lines):
            number, *data = row.split()
            if int(number) != lane or list(map(lambda s: int(s, 16), data)) != expected(case.removesuffix("_ref"), lane):
                raise ValueError(f"{case}: invocation {lane} has incorrect SSBO effects")
    check_guarded_breaks(binary)
    print(f"{len(cases)} shapes, 64 invocation images of 128 words each")


if __name__ == "__main__":
    main(sys.argv[1])
