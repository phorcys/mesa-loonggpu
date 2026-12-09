#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Collect cold GLES link and Vulkan pipeline timings for the pinned application corpus."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(command, *, directory=None, env=None):
    proc = subprocess.run(command, cwd=directory, env=env, capture_output=True, text=True, timeout=30)
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}: {(proc.stdout + proc.stderr)[-1600:]}")
    return proc.stdout


def get_timing(output, prefix):
    match = re.findall(rf"^{prefix} cpu_ns=(\d+) wall_ns=(\d+)$", output, re.MULTILINE)
    if len(match) != 1:
        raise ValueError("missing or ambiguous API timing")
    return dict(zip(("cpu_ns", "wall_ns"), map(int, match[0])))


def observe(args, scratch, env, gallium, app, name, program):
    if app == "glmark2":
        capture = args.gl_capture / name
        signature = [digest(capture / filename) for filename in ("program.vert", "program.frag")]
        output = run([scratch / "link"], directory=capture, env=env)
        interface = (f"linked=1 active_attributes={program['active_attributes']} "
                     f"active_uniforms={program['active_uniforms']} error=0x0")
        if interface not in output.splitlines() or str(gallium) not in output:
            raise ValueError("linked program interface or mapped Gallium library changed")
        timing = get_timing(output, "glLinkProgram")
    else:
        with TemporaryDirectory(dir=scratch) as capture_dir:
            capture = Path(capture_dir)
            vk_env = env | {"LD_PRELOAD": str(scratch / "pipeline.so"), "VKMARK_CAPTURE_REQUEST": "1"}
            output = run([args.vkmark, "--winsys", "headless", "--winsys-dir", args.vkmark_plugins,
                          "--data-dir", args.vkmark_data, "-b", program["scene"],
                          "-s", "x".join(map(str, program["extent"])), "-p", program["present"],
                          "--pixel-format", program["format"]], directory=capture, env=vk_env)
            signature = [digest(capture / f"module-{i}.spv") for i in range(2)]
            lines = output.replace("[cube] <default>:", "").splitlines()
            prefixes = ("vertex ", "attribute ", "attachment ", "stage ", "descriptor ",
                        "pipeline ", "viewport ")
            state = [line for line in lines if line.startswith(prefixes)]
            signature.append(hashlib.sha256(("\n".join(state) + "\n").encode()).hexdigest())
            timing = get_timing(output, "request rc=0")
    expected = [program["vertex_sha256"], program["fragment_sha256"]]
    if app == "vkmark":
        expected.append(program["state_sha256"])
    if signature != expected:
        raise ValueError(f"linked request changed: {signature}")
    return {"signature": signature, **timing, "status": "ok"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("gl-capture", "gallium-build", "icd", "vkmark", "vkmark-data", "vkmark-plugins"):
        parser.add_argument("--" + option, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--cpu", required=True, type=int)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    os.sched_setaffinity(0, {args.cpu})
    manifest = HERE / "lg200-application-corpus.json"
    corpus = json.loads(manifest.read_bytes())
    requests = [(app, name, program) for app in ("glmark2", "vkmark")
                for name, program in corpus[app]["programs"].items()]
    dri = args.gallium_build / "src/gallium/targets/dri"
    gallium, = dri.glob("libgallium-*.so")
    egl = args.gallium_build / "src/egl"
    icd = json.loads(args.icd.read_bytes())["ICD"]
    if icd["api_version"] != "1.3.0":
        parser.error("expected the LG200 development ICD at API 1.3.0")
    env = os.environ | {
        "VK_DRIVER_FILES": str(args.icd), "VK_ICD_FILENAMES": str(args.icd),
        "MESA_SHADER_CACHE_DISABLE": "true", "MESA_LOADER_DRIVER_OVERRIDE": "loonggpu",
        "LIBGL_DRIVERS_PATH": str(dri), "__EGL_VENDOR_LIBRARY_FILENAMES": str(egl / "devenv_glvnd_egl.json"),
        "LD_LIBRARY_PATH": os.pathsep.join([str(dri), str(egl), str(args.gallium_build / "src/gbm"),
                                            os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep),
    }
    with TemporaryDirectory() as work:
        scratch = Path(work)
        run(["cc", "-O2", str(HERE / "application-replay/link.c"), "-lEGL", "-lGLESv2", "-o", scratch / "link"])
        run(["cc", "-O2", "-fPIC", "-shared", str(HERE / "application-replay/pipeline.c"), "-ldl",
             "-lvulkan", "-o", scratch / "pipeline.so"])
        ledger = {
            "corpus_sha256": digest(manifest), "protocol": "cold-api-cpu-wall-v1",
            "rounds": args.rounds, "cpu": args.cpu, "host": platform.node(), "kernel": platform.release(),
            "governor": Path(f"/sys/devices/system/cpu/cpu{args.cpu}/cpufreq/scaling_governor").read_text().strip(),
            "shader_cache": "disabled", "gl_worker_sha256": digest(scratch / "link"),
            "vk_worker_sha256": digest(args.vkmark), "vk_observer_sha256": digest(scratch / "pipeline.so"),
            "gl_driver_sha256": digest(gallium), "vk_driver_sha256": digest(args.icd.parent / icd["library_path"]),
            "samples": [],
        }
        for i in range(-1, args.rounds):
            for app, name, program in (requests if i % 2 == 0 else reversed(requests)):
                try:
                    sample = observe(args, scratch, env, gallium, app, name, program)
                except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                    sample = {"status": "failed", "reason": str(exc)}
                if i >= 0:
                    ledger["samples"].append({"request": f"{app}/{name}", "round": i, **sample})
            if i >= 0:
                partial = args.output.with_suffix(args.output.suffix + ".partial")
                partial.write_text(json.dumps(ledger, indent=2) + "\n")
                partial.replace(args.output)
    return int(any(s["status"] != "ok" for s in ledger["samples"]))


if __name__ == "__main__":
    sys.exit(main())
