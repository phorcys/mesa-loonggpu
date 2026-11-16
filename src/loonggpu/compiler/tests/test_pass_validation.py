#!/usr/bin/env python3
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Compile each supported GLSL stage and each linked program through validation."""

import os
from pathlib import Path
import sys

from compile_results import compile_glsl


def main(compiler, sources):
    programs = [[source] for source in sources if source.suffix != ".geom"]
    for source in sources:
        vertex = source.with_suffix(".vert")
        if source.suffix == ".geom" or (source.suffix == ".frag" and vertex in sources):
            programs.append([vertex, source])

    env = dict(os.environ, MALLOC_PERTURB_="86", LCO_VALIDATE_PASSES="1",
               MESA_SHADER_CACHE_DISABLE="true", LCO_SSBO_SLOTS="1")
    for paths in programs:
        variants = [{}]
        if paths[0].suffix == ".vert":
            variants.append({"LCO_XFB_VARYINGS": "1"})
        if paths[0].name == "pressure_spill.comp":
            variants.append({"LOONG_SCRATCH_SPILL": "0"})
        for variant in variants:
            compile_glsl(compiler, paths, {**env, **variant})


if __name__ == "__main__":
    main(sys.argv[1], list(map(Path, sys.argv[2:])))
