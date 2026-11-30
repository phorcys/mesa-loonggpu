# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Build the large UBO conjunction through the Vulkan pipeline entry point."""

from pathlib import Path
import subprocess
import sys
import tempfile

compiler, runner = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix="loonggpu-retry-") as directory:
    source = Path(directory) / "checks.frag"
    binary = source.with_suffix(".spv")
    lines = [
        "#version 450",
        "layout(set=0, binding=1, std140) uniform Inputs { vec4 data[544]; } u;",
        "layout(location=0) out vec4 color;",
        "void main() { bool ok = true;",
    ]
    for i in range(1152):
        value = f"u.data[{256 + i // 4}][{i % 4}]"
        bound = 0.5 if i % 2 else 0.25
        lines.append(f"ok = all(bvec2(ok, abs({value} - {i + 1}.0) < {bound}));")
    lines.append("color = vec4(float(ok)); }")
    source.write_text("\n".join(lines))
    subprocess.run([compiler, "-V", source, "-o", binary], check=True, timeout=20)
    subprocess.run([runner, binary], check=True, timeout=95)
