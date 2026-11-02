#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright 2026 LoongGPU contributors
"""Generate Piglit GS record-boundary tests (no hardware submissions)."""

import argparse
from pathlib import Path


def points(vertices, attributes, point_size):
    # Keep every varying component live, with distinct weights per attribute.
    # Constant vertex coordinates isolate the output ABI from GS input reads.
    lines = ["[require]", "GL >= 3.2", "GLSL >= 1.50", "SIZE 256 256", "",
             "[vertex shader]", "#version 150", "void main() {}", "",
             "[geometry shader]", "#version 150", "layout(points) in;",
             f"layout(points, max_vertices = {vertices}) out;"]
    for a in range(attributes):
        lines += [f"out vec4 c{a};", f"uniform vec4 u{a};"]
    lines += ["void main() {"]
    for v in range(vertices):
        x, y = 16 + 32 * (v % 8), 16 + 32 * (v // 8)
        lines += [f"  gl_Position = vec4({(x + 0.5) / 128 - 1:.7f}, {(y + 0.5) / 128 - 1:.7f}, 0, 1);"]
        if point_size:
            lines += ["  gl_PointSize = 4.0;"]
        for a in range(attributes):
            lines += [f"  c{a} = u{a} + vec4({v * 0.001:.7f});"]
        lines += ["  EmitVertex();"]
    lines += ["}", "", "[fragment shader]", "#version 150"]
    for a in range(attributes):
        lines += [f"in vec4 c{a};"]
    lines += ["out vec4 color;", "void main() {"]
    weight_sum = attributes * (attributes + 1) / 2
    expr = " + ".join(f"{a + 1}.0 * c{a}" for a in range(attributes))
    lines += [f"  color = ({expr}) / {weight_sum:.1f};" if attributes else
              "  color = vec4(1);", "}", "", "[test]"]
    uniforms = [[0.08 + 0.07 * a + 0.02 * c for c in range(4)]
                for a in range(attributes)]
    for a, values in enumerate(uniforms):
        lines += [f"uniform vec4 u{a} " + " ".join(f"{v:.6f}" for v in values)]
    lines += ["clear color 0 0 0 0", "clear"]
    if point_size:
        lines += ["enable GL_PROGRAM_POINT_SIZE"]
    lines += ["draw arrays GL_POINTS 0 1"]
    for v in range(vertices):
        x, y = 16 + 32 * (v % 8), 16 + 32 * (v // 8)
        expected = [sum((a + 1) * (values[c] + v * 0.001)
                        for a, values in enumerate(uniforms)) / weight_sum
                    for c in range(4)] if attributes else [1] * 4
        lines += [f"probe rgba {x} {y} " + " ".join(f"{e:.6f}" for e in expected)]
        if point_size:
            lines += [f"probe rgba {x + 3} {y} 0 0 0 0"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for vertices in (3, 4, 5, 8, 9, 12, 13, 16, 17, 24, 32):
        for attributes in (0, 1, 2, 3, 5):
            for point_size in (False, True):
                name = f"points-{vertices}-varyings-{attributes}-size-{int(point_size)}"
                (args.output / f"{name}.shader_test").write_text(
                    points(vertices, attributes, point_size))


if __name__ == "__main__":
    main()
