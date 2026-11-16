# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Only successfully linked shader programs may reach the backend."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from compile_results import compile_glsl

compiler, fixed_ssbo = sys.argv[1:]
env = dict(os.environ, LCO_SSBO_SLOTS="1")
compile_glsl(compiler, [Path(fixed_ssbo)], env)

with tempfile.TemporaryDirectory() as directory:
    vert = Path(directory) / "varying.vert"
    frag = Path(directory) / "varying.frag"
    vert.write_text("""#version 450
out vec4 value;
void main() { value = gl_Position = vec4(float(gl_VertexID)); }
""")
    fs = """#version 450
in vec4 value;
out vec4 color;
void main() { color = vec4(value.x); }
"""
    frag.write_text(fs)
    compile_glsl(compiler, [vert, frag], env)
    frag.write_text(fs.replace("in vec4", "in vec3"))
    run = subprocess.run([compiler, "--stats-json", vert, frag], env=env,
                         capture_output=True, text=True, timeout=60)
    backend = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    if run.returncode != 3 or backend:
        sys.exit(f"mismatched varyings reached compilation or abnormal exit {run.returncode}\n"
                 f"{run.stdout}\n{run.stderr}")
