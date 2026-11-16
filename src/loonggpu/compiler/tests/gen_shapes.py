# SPDX-License-Identifier: MIT
"""Enumerate the LG200 M0 mixed-stage GLSL corpus and verify its pinned inputs."""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "shapes-m0" / "manifest.tsv"
SEED = 200


def shader(depth, variant, salt):
    stage = "comp" if variant < 20 else "frag" if variant < 24 else "geom"
    tags = ["divergent"]
    if stage == "comp":
        lines = ["layout(local_size_x=8, local_size_y=8) in;",
                 "layout(std430, binding=0) buffer B { uint data[]; };", "void main() {",
                 "   uint id = gl_LocalInvocationID.x + 8u * gl_LocalInvocationID.y;",
                 "   uint x = data[id];", "   uint acc = x;"]
        # Vary one structured loop dimension independently of the nested arms.
        loop = variant % 5
        if loop:
            tags.append(("counted", "break", "continue", "nested-loop")[loop - 1])
            lines.append("   for (uint i = 0u; i < (x & 3u); ++i) {")
            if loop == 2:
                lines.append("      if (((x + i) & 7u) == 2u) break;")
            if loop == 3:
                lines.append("      if (((x + i) & 1u) == 0u) continue;")
            if loop == 4:
                lines.append("      for (uint j = 0u; j < ((x >> 2) & 3u); ++j) acc += j + i;")
            else:
                lines.append("      acc += i + 1u;")
            lines.append("   }")
        if variant // 5 in (1, 3):
            tags.append("uniform")
            lines.append("   if (gl_NumWorkGroups.x == 1u) acc += 11u;")
        if variant // 5 >= 2:
            tags.append("predicate")
            lines.append("   acc += (x & 1u) != 0u ? 5u : 3u;")
    elif stage == "frag":
        lines = ["layout(location=0) in vec2 uv;", "layout(location=0) out vec4 color;",
                 "void main() {", "   uint x = uint(abs(uv.x) * 128.0);", "   uint acc = x;"]
        if variant in (20, 22):
            tags.append("wqm")
            lines.append("   float dx = dFdx(uv.y);")
        if variant in (21, 22):
            tags.append("discard")
            lines.append("   if (uv.y < 0.125) discard;")
        if variant == 23:
            tags.append("helper")
            lines.append("   if (gl_HelperInvocation) acc ^= 13u;")
    else:
        lines = ["layout(points) in;", "layout(points, max_vertices=1) out;",
                 "void main() {", "   uint x = uint(gl_PrimitiveIDIn);", "   uint acc = x;"]
        tags.append("emit")
    target = (37 * (salt % 64)) % 213
    for level in range(depth):
        indent = "   " * (level + 1)
        lines.append(f"{indent}if (((x ^ {target}u) & {1 << level}u) == 0u) {{")
        lines.append(f"{indent}   acc += {level + 1}u;")
    for level in reversed(range(depth)):
        indent = "   " * (level + 1)
        lines.extend([indent + "} else {", f"{indent}   acc ^= {salt + 3 * level}u;", indent + "}"])
    if stage == "comp":
        lines.append("   data[id + 64u] = acc;")
    elif stage == "frag":
        w = "dx" if "wqm" in tags else "uv.y"
        lines.append(f"   color = vec4(float(acc), {w}, uv.x, 1.0);")
    else:
        lines.extend(["   gl_Position = gl_in[0].gl_Position + vec4(float(acc), 0, 0, 0);",
                      "   EmitVertex();", "   EndPrimitive();"])
    return stage, ",".join(tags), "\n".join(["#version 450", *lines, "}", ""])


def cases(seed=SEED):
    for depth in range(1, 9):
        for variant in range(25):
            salt = 1 + (seed + 19 * depth + 23 * variant) % 127
            stage, tags, source = shader(depth, variant, salt)
            yield f"d{depth}-v{variant:02d}.{stage}", depth, variant, salt, tags, source


def expected_word(lane, depth, variant, salt):
    x = acc = (37 * lane) % 213
    loop = variant % 5
    for i in range(x % 4 if loop else 0):
        if loop == 2 and (x + i) % 8 == 2:
            break
        if loop == 3 and (x + i) % 2 == 0:
            continue
        acc += sum(i + j for j in range((x >> 2) % 4)) if loop == 4 else i + 1
    if variant // 5 in (1, 3):
        acc += 11
    if variant // 5 >= 2:
        acc += 5 if x & 1 else 3
    for level in range(depth):
        if ((x ^ ((37 * (salt % 64)) % 213)) >> level) & 1:
            acc ^= salt + 3 * level
            break
        acc += level + 1
    return acc


def generate(directory, seed=SEED, verify=True):
    directory.mkdir(exist_ok=True, parents=True)
    rows = ["file\tstage\tdepth\tfeatures\tsha256"]
    for name, depth, _, _, tags, source in cases(seed):
        raw = source.encode()
        (directory / name).write_bytes(raw)
        rows.append(f"{name}\t{name.split('.')[-1]}\t{depth}\t{tags}\t{hashlib.sha256(raw).hexdigest()}")
    data = ("\n".join(rows) + "\n").encode()
    if verify and data != MANIFEST.read_bytes():
        raise ValueError("generated shapes differ from the frozen manifest")
    (directory / "manifest.tsv").write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    generate(args.directory, args.seed, verify=args.seed == SEED)
