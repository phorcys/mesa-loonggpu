#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Differential value check for a GLSL shape pair on the LoongGPU driver.

Compiles two fragment shaders, renders each through tests/glsl_runner.c and
compares the two images.  The pair must be semantically identical, so with
--expect same (the default) a difference is a failure; --expect differ pins a
known-broken shape so the check can be run before the fix lands.

It needs a GPU, the driver's dev ICD and a built glsl_runner, so it is not part
of meson test:
  cc -O1 -o glsl_runner tests/glsl_runner.c -lvulkan
  VK_DRIVER_FILES=<dev icd> VK_ICD_FILENAMES=<same> \
  MESA_SHADER_CACHE_DISABLE=true \
  test/glsl_runner_check.py --runner ./glsl_runner \
      tests/shapes/per_lane_break.frag tests/shapes/per_lane_break_flag.frag
"""
import argparse
import os
import subprocess
import sys
import tempfile


def compile_glsl(src, out):
    subprocess.run(["glslangValidator", "-V", "-o", out, src], check=True,
                   stdout=subprocess.DEVNULL)


def render(runner, frag_spv, vert_spv, out_ppm, size):
    env = dict(os.environ)
    env["MESA_SHADER_CACHE_DISABLE"] = "true"
    subprocess.run([runner, frag_spv, vert_spv, out_ppm, str(size[0]), str(size[1])],
                   check=True, env=env, stderr=subprocess.DEVNULL)
    with open(out_ppm, "rb") as f:
        data = f.read()
    width, height = size
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    if not data.startswith(header) or len(data) != len(header) + width * height * 3:
        raise ValueError(f"{out_ppm}: expected a complete {width}x{height} RGB image")
    return data[len(header):]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--expect", choices=("same", "differ"), default="same")
    parser.add_argument("--size", default="8x8")
    parser.add_argument("frag_a")
    parser.add_argument("frag_b")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.split("x"))
    if width <= 0 or height <= 0:
        parser.error("image dimensions must be positive")
    here = os.path.dirname(os.path.abspath(__file__))
    vert = os.path.join(here, "shapes", "fullscreen.vert")
    with tempfile.TemporaryDirectory() as tmp:
        vert_spv = os.path.join(tmp, "full.vert.spv")
        compile_glsl(vert, vert_spv)
        images = []
        for name, src in (("a", args.frag_a), ("b", args.frag_b)):
            spv = os.path.join(tmp, name + ".frag.spv")
            compile_glsl(src, spv)
            images.append(render(args.runner, spv, vert_spv,
                                 os.path.join(tmp, name + ".ppm"),
                                 (width, height)))
    if len(images[0]) != len(images[1]):
        print("image sizes differ", file=sys.stderr)
        return 2
    mismatched = sum(1 for i in range(0, len(images[0]), 3)
                     if max(abs(images[0][i + c] - images[1][i + c])
                            for c in range(3)) > 1)
    print(f"{mismatched} of {len(images[0]) // 3} pixels differ")
    differs = mismatched != 0
    if differs != (args.expect == "differ"):
        print(f"unexpected: the images {'differ' if differs else 'match'}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
