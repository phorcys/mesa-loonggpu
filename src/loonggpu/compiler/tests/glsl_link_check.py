# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Check linked GLSL compilation and the final assembly listing."""

import json
import os
from pathlib import Path
import re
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
    run = subprocess.run([compiler, "--stats-json", "--asm", vert, frag],
                         env=dict(env, LCO_DUMP_IR="1"), capture_output=True,
                         text=True, timeout=60, check=True)
    results = [json.loads(line) for line in run.stdout.splitlines()
               if line.startswith("{")]
    counts = [result["instructions"] for result in results
              if result["event"] == "result"]
    listings = re.findall(
        r"^; MESA_SHADER_(?:VERTEX|FRAGMENT) \((\d+) instructions\)\n"
        r"((?:(?:@p[0-3] )?[a-z][a-z0-9_.]*(?: [^\n]*)?\n)+)",
        run.stderr, re.MULTILINE)
    if ([int(count) for count, _ in listings] != counts or len(counts) != 2
            or any(len(asm.splitlines()) != int(count)
                   or not asm.endswith("exit\n") for count, asm in listings)
            or not re.search(r"^@p[0-3] v_mov\.b32 v\d+, ", run.stderr, re.MULTILINE)
            or re.search(r"asm\[|code\[|--- pre-RA ---|%\d+:", run.stderr)):
        sys.exit(f"expected final LG200 assembly for both stages\n{run.stderr}")
    frag.write_text(fs.replace("in vec4", "in vec3"))
    run = subprocess.run([compiler, "--stats-json", vert, frag], env=env,
                         capture_output=True, text=True, timeout=60)
    backend = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    if run.returncode != 3 or backend:
        sys.exit(f"mismatched varyings reached compilation or abnormal exit {run.returncode}\n"
                 f"{run.stdout}\n{run.stderr}")

    frag.write_text(fs.replace("#version 450", """#version 450
#extension GL_LCO_nonexistent : require"""))
    run = subprocess.run([compiler, "--stats-json", vert, frag], env=env,
                         capture_output=True, text=True, timeout=60)
    backend = [line for line in run.stdout.splitlines() if line.startswith("{")]
    if run.returncode != 3 or backend:
        sys.exit(f"invalid fragment shader reached compilation or abnormal exit {run.returncode}\n"
                 f"{run.stdout}\n{run.stderr}")
