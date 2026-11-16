# SPDX-License-Identifier: MIT
"""Exercise nested LG200 mask splits that survive NIR if-conversion."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def shader(depth, pattern):
    lines = ["#version 450", "layout(local_size_x=8,local_size_y=8) in;",
             "layout(std430,binding=0) volatile buffer B { uint data[]; };",
             "void main() {", "uint id=gl_LocalInvocationID.x+8u*gl_LocalInvocationID.y;",
             "uint x=data[id];"]
    for i in range(depth):
        bit = 1 << i
        lines.extend([f"if ((x & {bit}u) == {pattern & bit}u) {{",
                      f"  data[id+64u]={pattern * 32 + i + 1}u;"])
    for i in reversed(range(depth)):
        lines.append(f"}} else {{ data[id+64u]={pattern * 32 + i + 20}u; }}")
    return "\n".join(lines + ["}", ""])


def partitions(binary, path, depth):
    env = os.environ | dict(LCO_SSBO_SLOTS="1",
                            LCO_RA_VERIFY="values", LCO_TRACE_DIVIF="1", LCO_DUMP_PASS_IR="layout")
    proc = subprocess.run([binary, "--stats-json", path], check=True, text=True,
                          capture_output=True, timeout=90, env=env)
    headers = re.findall(r"^divergent if bb\d+ ", proc.stderr, re.M)
    layout = proc.stderr.split("--- layout ---\n")[1]
    sites = []
    for header, body in re.findall(r"^BB(\d+):\n((?:   [^\n]*\n)+)", layout, re.M):
        # A discard may contain a comparison without a wave branch. The
        # selector trace independently checks how many split heads to expect.
        if "v_cmp_" not in body:
            continue
        if not re.search(r"^   (?:czb|cb) ", body, re.M):
            if path.suffix == ".comp":
                raise ValueError(f"{path.name}: missing split at BB{header}")
            continue
        if header == "0":
            # Entry quad expansion belongs to the ABI prelude.
            body = re.sub(r"(\[entry-capture\]\n)   \w+ = s_wqm_b32 [^\n]+\n", r"\1", body)
        ops = re.findall(r"^   [^=\n]+ = (\w+)", body, re.M)
        algebra = [op for op in ops if op.startswith("v_cmp_") or
                   op in ("s_and_b32", "s_andn2_b32", "s_or_b32", "s_xor_b32", "s_not_b32", "s_wqm_b32")]
        sites.append(dict(block=int(header), algebra=algebra))
    if len(sites) != depth or len(headers) != depth:
        raise ValueError(f"{path.name}: selected {len(headers)}, laid out {len(sites)}, expected {depth}")
    fills = len(re.findall(r"^   p12[4-7] = s_mov_b32 ", layout, re.M))
    return dict(headers=sites, fills=fills, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def check_case(binary, path, depth, pattern):
    sites = partitions(binary, path, depth)
    env = os.environ | dict(LCO_SSBO_SLOTS="1", LCO_RA_VERIFY="values")
    result = subprocess.run([binary, "--replay-compute-wave", path], check=True,
                            text=True, capture_output=True, timeout=90, env=env)
    initial = [(37 * i) % 213 for i in range(64)]
    for first, line in zip((0, 32), result.stdout.splitlines(), strict=True):
        index, *words = line.split()
        expected = initial + [0xa5a5a5a5] * 64
        for lane in range(first, first + 32):
            # The least significant mismatching bit chooses the first else.
            diff = (initial[lane] ^ pattern) & ((1 << depth) - 1)
            arm = 19 + (diff & -diff).bit_length() if diff else depth
            expected[lane + 64] = 32 * pattern + arm
        if int(index) != first or [int(w, 16) for w in words] != expected:
            raise ValueError(f"{path.name}: wave {first // 32} differs from the CPU")

    return sites


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    rows = {}
    with TemporaryDirectory() as tmp:
        for depth in range(1, 9):
            for variant in range(25):
                pattern = (37 * ((variant + depth) % 64)) % 213
                path = Path(tmp) / f"d{depth}-v{variant:02}.comp"
                path.write_text(shader(depth, pattern))
                rows[path.name] = check_case(args.compiler.resolve(), path, depth, pattern)
        # Both stores and the discard observe exact coverage. The derivative
        # variant additionally needs helper execution inside the shader.
        template = Path(__file__).with_name("m0_nested_discard.frag").read_text()
        fragments = {}
        for wqm in (False, True):
            path = Path(tmp) / ("quad.frag" if wqm else "exact.frag")
            path.write_text(template if wqm else template.replace("dFdx(uv.x)", "uv.x"))
            fragments[path.name] = partitions(args.compiler.resolve(), path, 2)
    costs = Counter(len(site["algebra"]) for row in rows.values() for site in row["headers"])
    if args.json:
        args.json.write_text(json.dumps(dict(cases=rows, counts=costs, fragment_cases=fragments), indent=2) + "\n")
    print(f"{len(rows)} programs, {sum(costs.values())} splits, mask algebra {dict(costs)}")
    fragment_costs = {name: [len(site["algebra"]) for site in row["headers"]]
                      for name, row in fragments.items()}
    print(f"fragment mask constructors per split {fragment_costs}")
    return max(costs) > 2 or any(max(sizes) > 2 for sizes in fragment_costs.values())


if __name__ == "__main__":
    raise SystemExit(main())
