# SPDX-License-Identifier: MIT
"""Run the M0 compute readbacks on a development ICD, preserving each case."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess

from m0_reference_shapes import expected as expected_shape

HERE = Path(__file__).resolve().parent
CASES = ("basic", "mask_depth", "mask_depth40", "mask_depth100", "mask_depth200", "m0_break_store", "m0_scc_branches", "two_breaks", "two_breaks_ref", "m0_loop_compare", "m0_nested_merge", "m0_nested_merge_live")


MERGES = ("fallthrough_merge", "join_with_stores", "m0_merge_select", "m0_merge_live")


def merge_words(name, first=0, count=64):
    initial = [37 * i % 213 for i in range(64)] + [0xa5a5a5a5] * 64
    words = initial.copy()
    for i in range(first, first + count):
        a, b = initial[i], initial[i ^ 1]
        if name == "m0_merge_select":
            words[i + 64] = (a ^ b) + a if a > 10 else a + b + b
            continue
        r = a
        if a > 10:
            words[i], r = a + 1, 3 * a
        elif name == "join_with_stores":
            words[i], r = (a - 1) & 0xffffffff, a + 7
        words[i + 64] = (a ^ r) if name == "m0_merge_live" else r
    return initial, words


FACTORS = (1.0, 2.0, 4.0, 0.5)
RESULT_MODIFIERS = {f"add-mod{scale}-clmp{clamp}": (factor, clamp)
                    for scale, factor in enumerate(FACTORS) for clamp in (0, 1)}


FLAGS = ("add-flag", "sub-flag", "add-condition", "sub-condition")


def loop_compare_words(first=0, count=64):
    initial = [37 * lane % 213 for lane in range(64)] + [0xa5a5a5a5] * 64
    words = initial.copy()
    for lane in range(first, first + count):
        x = initial[lane]
        f, = struct.unpack('<f', struct.pack('<I', 0x1fc00000 + ((x & 3) << 29)))
        a, b = x, lane
        for _ in range(3 + (x & 7)):
            if f > 0.5:
                break
            a, b = 5 * a + 3, 5 * b + 7
        words[lane], words[64 + lane] = a, b
    return initial, words


def reference(name):
    if name in ("m0_nested_merge", "m0_nested_merge_live"):
        second = name == "m0_nested_merge_live"
        initial = [i % 16 for i in range(64)] + [0xa5a5a5a5] * (320 if second else 256)
        expected = initial.copy()
        for lane, value in enumerate(initial[:64]):
            if value > 9:
                offset, result = 64, value * 2
            elif value > 3:
                offset, result = 128, value + 5
            else:
                offset, result = 192, value ^ 0x55
            expected[offset + lane] = value
            expected[256 + lane] = result
            if second:
                expected[320 + lane] = result if value > 3 else value + 0x71
        fmt = f"<{len(initial)}I"
        return struct.pack(fmt, *initial), struct.pack(fmt, *expected)
    if name in ("two_breaks", "two_breaks_ref"):
        initial = [37 * i % 213 for i in range(64)] + [0xa5a5a5a5] * 64
        expected = [expected_shape("two_breaks", i)[i] for i in range(64)] + initial[64:]
        return struct.pack("<128I", *initial), struct.pack("<128I", *expected)
    if name in MERGES or name == "m0_loop_compare":
        initial, expected = loop_compare_words() if name == "m0_loop_compare" else merge_words(name)
        return struct.pack("<128I", *initial), struct.pack("<128I", *expected)
    if name in FLAGS:
        a = [0, 1, 0xfffffffe, 0xffffffff, 1, 0x80000000, 0, 37] * 4
        b = [1, 0xffffffff, 2, 0, 1, 0x80000000, 0, 41] * 4
        add = name.startswith("add")
        words = [((x + y) if add else (x - y)) & 0xffffffff for x, y in zip(a, b)]
        bits = [int(x + y > 0xffffffff if add else x < y) for x, y in zip(a, b)]
        flags = [9 if bit else 13 for bit in bits] if name.endswith("condition") else bits
        return struct.pack("<64I", *a, *b), struct.pack("<64I", *words, *flags)
    if name in ("wide-add", "wide-sub"):
        inputs = [((i * 37) << 32) | (0, 1, 0xfffffffe, 0xffffffff)[i % 4] for i in range(32)]
        operand = 0x1200000001
        results = [(x + operand if name == "wide-add" else x - operand) & 0xffffffffffffffff
                   for x in inputs]
        return struct.pack("<32Q", *inputs), struct.pack("<32Q", *results)
    if name in RESULT_MODIFIERS:
        factor, clamp = RESULT_MODIFIERS[name]
        xs = [-4.0, -0.25, -0.125, 0.0, 0.5, 1.5, math.inf, -math.inf] * 4
        if clamp:
            xs[-2:] = [math.nan, -math.nan]
        ys = [0.25] * 32
        result = [(x + y) * factor for x, y in zip(xs, ys)]
        if clamp:
            result = [min(v, 1.0) if v > 0.0 else 0.0 for v in result]
        return struct.pack("<64f", *xs, *ys), struct.pack("<64f", *result, *ys)
    initial = [(37 * i) % 213 for i in range(64)]
    expected = initial.copy()
    if name == "basic":
        expected = [i + 8 for i in range(64)]
    elif name == "m0_scc_branches":
        for i in range(64):
            group = i // 8
            expected[i] += 30 * (group < 3) + 13 * (group == 5) + 17 * (group >= 6)
    elif name == "m0_break_store":
        for lane in range(32):
            value = initial[lane]
            for i in range(5):
                k = lane + i
                if k % 16 == 0:
                    expected[32 + lane] = value
                    break
                for mod in (8, 4, 2, 1):
                    if k % mod == 0:
                        value += mod
            expected[lane] = value
    else:
        depth = int(name.removeprefix("mask_depth") or "14")
        expected = [v + min(depth, max(0, v - 1)) for v in initial]
    return struct.pack("<64I", *initial), struct.pack("<64I", *expected)


def kernel_log():
    return subprocess.check_output(["journalctl", "-k", "-b", "--no-pager", "-o", "short-monotonic"])


def run_case(runner, directory, name):
    directory.mkdir()
    source = HERE / (f"{name}.comp" if name.startswith("m0_") else f"corpus/{name}.comp")
    if name in ("two_breaks", "two_breaks_ref") or (name in MERGES and not name.startswith("m0_")):
        source = HERE / "shapes" / (name + ".comp")
    defines = []
    env = os.environ.copy()
    if name == "m0_nested_merge_live":
        source = HERE / "m0_nested_merge.comp"
        defines = ["-DSECOND_JOIN=1"]
    if name == "m0_scc_branches":
        env["LCO_DUMP_PASS_IR"] = "layout"
    if name in RESULT_MODIFIERS:
        source = HERE / "m0_result_mod.comp"
        factor, clamp = RESULT_MODIFIERS[name]
        defines = [f"-DFACTOR={factor}", f"-DCLAMP={clamp}"]
        env["LCO_DUMP_PASS_IR"] = "layout"
    if name in ("wide-add", "wide-sub"):
        source = HERE / "m0_wide.comp"
        defines = [f"-DSUBTRACT={int(name == 'wide-sub')}"]
        env["LCO_DUMP_PASS_IR"] = "layout"
    if name in FLAGS:
        source = HERE / "m0_extended.comp"
        defines = [f"-DSUBTRACT={int(name.startswith('sub'))}",
                   f"-DCONDITION={int(name.endswith('condition'))}"]
        env["LCO_DUMP_PASS_IR"] = "layout"
    spv = directory / "shader.spv"
    subprocess.run(["glslangValidator", "-V", *defines, "-o", spv, source], check=True, timeout=30)
    subprocess.run(["spirv-val", spv], check=True, timeout=30)
    initial, expected = reference(name)
    (directory / "input").write_bytes(initial)
    (directory / "expected").write_bytes(expected)
    actual = directory / "actual"
    before = kernel_log()
    (directory / "kernel.before").write_bytes(before)
    # Only the eight-invocation fixtures span eight workgroups. The shape
    # pairs use a single 8x8 group and index their SSBO with that grid width.
    groups = 8 if name in ("basic", "m0_scc_branches") or name.startswith("mask_depth") else 1
    args = [runner, "--words", spv, directory / "input", actual, str(groups)]
    try:
        with (directory / "worker.log").open("wb") as log:
            result = subprocess.run(args, stdout=log, stderr=log, env=env, timeout=15).returncode
    except subprocess.TimeoutExpired:
        result = "timeout"
    after = kernel_log()
    delta = after[len(before):] if after.startswith(before) else after
    (directory / "kernel.delta").write_bytes(delta)
    passed = result == 0 and not delta and actual.is_file() and actual.read_bytes() == expected
    record = dict(case=name, result=result, groups=groups, kernel_delta_bytes=len(delta),
                  spirv_sha256=hashlib.sha256(spv.read_bytes()).hexdigest())
    if name in RESULT_MODIFIERS:
        # Each shape has a single FP32 add. A correct readback from an
        # unfused multiply or clamp must still fail instruction selection.
        layout = (directory / "worker.log").read_text(errors="replace")
        adds = re.findall(r"^   v\d+ = v_add_f32 ([^\n]+)$", layout, re.M)
        modifiers = []
        for operands in adds:
            scale = re.search(r"\bmod\((\d+)\)", operands)
            clamp_bit = re.search(r"\bclmp\((\d+)\)", operands)
            modifiers.append((int(scale[1]) if scale else 0, int(clamp_bit[1]) if clamp_bit else 0))
        expected_fields = (FACTORS.index(factor), clamp)
        record.update(expected_fields=expected_fields, selected_fields=modifiers)
        passed = passed and modifiers == [expected_fields]
    if name in FLAGS:
        layout = (directory / "worker.log").read_text(errors="replace")
        op = "sub" if name.startswith("sub") else "add"
        writers = re.findall(rf"^   v\d+, ([sp]\d+) = v_{op}_u32 ", layout, re.M)
        uses = re.findall(r"^   v\d+ = v_select_b32 (.+)$", layout, re.M)
        constants = ("0x00000009, 0x0000000d" if name.endswith("condition")
                     else "0x00000001, 0x00000000")
        record.update(arithmetic_flag_words=writers, selects=uses)
        passed = passed and len(writers) == 1 and uses == [f"{constants}, {writers[0]}"]
    if name == "m0_scc_branches":
        layout = (directory / "worker.log").read_text(errors="replace")
        conditions = re.findall(r"^   czb (s\d+|scc128),", layout, re.M)
        record["branch_conditions"] = conditions
        passed = (passed and len(conditions) == 4 and conditions[0] == conditions[3]
                  and conditions[0] != "scc128" and conditions[1:3] == ["scc128"] * 2)
    record["passed"] = passed
    (directory / ("pass.json" if passed else "quarantine.json")).write_text(json.dumps(record))
    print(name, "PASS" if passed else "FAIL", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--result-modifiers", action="store_true", help="also run eight compiled FP32 add variants")
    parser.add_argument("--wide", action="store_true", help="also check 32-lane integer carry and borrow")
    args = parser.parse_args()
    manifest = os.environ["VK_DRIVER_FILES"]
    if os.environ["VK_ICD_FILENAMES"] != manifest or os.environ["MESA_SHADER_CACHE_DISABLE"] != "true":
        parser.error("set both loader variables to the development ICD and disable the shader cache")
    args.results.mkdir()
    icd = json.loads(Path(manifest).read_text())["ICD"]
    (args.results / "icd.json").write_text(json.dumps(dict(icd,
        sha256=hashlib.sha256(Path(icd["library_path"]).read_bytes()).hexdigest())))
    failures = 0
    cases = (*CASES, *RESULT_MODIFIERS) if args.result_modifiers else CASES
    cases = (*cases, *MERGES)
    if args.wide:
        cases = (*cases, "wide-add", "wide-sub", *FLAGS)
    for name in cases:
        if run_case(args.runner.resolve(), args.results / name, name):
            continue
        failures += 1
        if name == "basic" or not run_case(args.runner.resolve(), args.results / f"{name}-control", "basic"):
            break
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
