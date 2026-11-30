# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Link a vertex shader with two pressure levels through the Vulkan frontend."""

from pathlib import Path
import subprocess
import sys
import tempfile

compiler, runner = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="loonggpu-vertex-pressure-") as directory:
    modules = []
    for count in (4, 300):
        source = Path(directory) / f"pressure-{count}.vert"
        binary = source.with_suffix(".spv")
        lines = [
            "#version 450",
            "layout(location=0) in uint base;",
            "layout(set=0, binding=0, std430) buffer Data { uint data[]; };",
            "void main() {",
        ]
        lines.extend(f"uint x{i} = data[base + {i}u];" for i in range(count))
        lines.append("uint sum = x0, parity = 0u;")
        lines.extend(f"sum += x{i}; parity ^= x{i};" for i in range(1, count))
        lines.append("data[0] = sum + parity; gl_Position = vec4(0, 0, 0, 1); }")
        source.write_text("\n".join(lines))
        subprocess.run([compiler, "-V", source, "-o", binary], timeout=20, check=True)
        modules.append(binary)
    subprocess.run([runner, *modules], check=True, timeout=80)
