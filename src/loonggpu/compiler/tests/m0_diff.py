# SPDX-License-Identifier: MIT
"""Compare compiler layouts and replay deterministic GLSL control-flow shapes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import gen_shapes

from control_shape_diff import phase_hashes
from m0_reference_shapes import PAIRS, SINGLES, expected


def capture(compiler, source):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LCO_")}
    env.update(MESA_SHADER_CACHE_DISABLE="true", LCO_SSBO_SLOTS="1")

    def run(option, **flags):
        return subprocess.run([compiler, option, source], capture_output=True, text=True,
                              env=env | flags, check=True, timeout=90)

    replay = run("--replay-compute-shape", LCO_DUMP_PASS_IR="all")
    lines = replay.stdout.splitlines()
    if len(lines) != 64:
        raise ValueError(f"{source}: incomplete replay")
    for lane, line in enumerate(lines):
        idx, *words = line.split()
        if int(idx) != lane or [int(word, 16) for word in words] != expected(source.stem.removesuffix("_ref"), lane):
            raise ValueError(f"{source}: lane {lane} differs from reference")
    stats, = layout_stats(compiler, [source], env)
    return dict(memory=hashlib.sha256(replay.stdout.encode()).hexdigest(),
                masks=stats["physical_mask_moves"], phases=phase_hashes(replay.stderr),
                **{key: stats[key] for key in ("instructions", "sgpr", "vgpr", "code_blake3",
                                              "ir_spill_loads", "ir_spill_stores")})


def loop_partitions(text, expected):
    """Locate the generated loops by their latch and wave exit in final MIR."""
    blocks = {int(index): body.splitlines() for index, body in
              re.findall(r"^BB(\d+):\n((?:   [^\n]*\n)+)", text, re.M)}
    sites = []
    for latch, body in blocks.items():
        back = re.fullmatch(r"   b (0x[0-9a-f]+)", body[-1])
        if not back or (header := int(back[1], 16)) >= latch:
            continue
        region = []
        for index in range(header, latch + 1):
            region.extend(blocks.get(index, []))
            exit_branch = re.fullmatch(r"   czb [^,]+, (0x[0-9a-f]+)", region[-1])
            if exit_branch and int(exit_branch[1], 16) > latch:
                break
        else:
            raise ValueError(f"loop bb{header}..bb{latch} lacks a forward exit")
        constructors = [line.strip() for line in region if
                        re.search(r" = (?:v_cmp_\w+|s_(?:andn2|and|or|xor|not)_b32) ", line)]
        if not 1 <= len(constructors) <= 2:
            raise ValueError(f"loop bb{header}..bb{latch} has {constructors}")
        sites.append(dict(header=header, latch=latch, constructors=constructors))
    if len(sites) != expected:
        raise ValueError(f"found {len(sites)} loop exits, expected {expected}")
    return sites


def layout_stats(binary, files, env, loops=None):
    proc = subprocess.run([binary, "--stats-json", *files], env=env | {"LCO_DUMP_PASS_IR": "layout"},
                          capture_output=True, text=True, timeout=90)
    stages = [r for line in proc.stdout.splitlines() if line.startswith("{")
              and (r := json.loads(line))["event"] == "result"]
    expected_stages = [{".vert": 0, ".geom": 3, ".frag": 4, ".comp": 5}[f.suffix] for f in files]
    if proc.returncode or [s["stage"] for s in stages] != expected_stages or any(s["status"] for s in stages):
        raise ValueError(f"{files[-1].name}: {binary}: {proc.stdout[-400:]} {proc.stderr[-800:]}")
    layouts = []
    recording = False
    for line in proc.stderr.splitlines():
        if line.startswith(("--- ", "   asm[", "   code[")):
            recording = line == "--- layout ---"
            if recording:
                layouts.append([])
        elif recording and line.startswith("   "):
            layouts[-1].append(line.split(", pj2:", 1)[0])
    metrics = []
    for stage, layout in zip(stages, layouts, strict=True):
        if stage["instructions"] != len(layout):
            raise ValueError(f"{files[-1]}: incomplete layout")
        row = {k: stage[k] for k in ("stage", "instructions", "sgpr", "vgpr", "ir_spill_loads",
                                     "ir_spill_stores", "shared_bytes", "scratch_bytes_per_invocation",
                                     "code_blake3")}
        row["physical_mask_moves"] = sum(bool(re.search(r"\b[vs]_mov\w*", line)
                                              and re.search(r"\bp12[4-7]\b", line)) for line in layout)
        if loops is not None:
            row["loop_exits"] = loop_partitions(proc.stderr, loops)
        metrics.append(row)
    return metrics


def check_break_store(candidate, directory, env):
    # An exit arm with an observable store cannot snapshot under all pending
    # lanes. Check both the store and the final accumulator in each wave.
    depth, variant, salt = 3, 2, 50
    _, _, source = gen_shapes.shader(depth, variant, salt)
    source = source.replace("== 2u) break;", "== 2u) { data[id] = 0x12340000u + i; break; }")
    shader = directory / "break-store.comp"
    shader.write_text(source)
    run = subprocess.run([candidate, "--replay-compute-wave", shader], env=env,
                         capture_output=True, check=True, text=True, timeout=90)
    for first, line in zip((0, 32), run.stdout.splitlines(), strict=True):
        image = [(37 * i) % 213 for i in range(64)] + [0xa5a5a5a5] * 64
        for lane in range(first, first + 32):
            x = image[lane]
            for i in range(x % 4):
                if (x + i) % 8 == 2:
                    image[lane] = 0x12340000 + i
                    break
            image[64 + lane] = gen_shapes.expected_word(lane, depth, variant, salt)
        start, *words = line.split()
        if int(start) != first or [int(word, 16) for word in words] != image:
            raise ValueError(f"{shader}: break store or exit phi differs in wave {first // 32}")


def mixed(candidate, reference, output, quick):
    env = os.environ | {"LCO_SSBO_SLOTS": "1", "MESA_SHADER_CACHE_DISABLE": "true"}
    rows = {}
    with TemporaryDirectory() as scratch:
        directory = Path(scratch)
        gen_shapes.generate(directory)
        check_break_store(candidate, directory, env | {"LCO_RA_VERIFY": "values"})
        for name, depth, variant, salt, _, _ in gen_shapes.cases():
            if quick and variant not in ((depth * 3) % 20, 20 + (depth % 5)):
                continue
            source = directory / name
            files = [source]
            if source.suffix == ".geom":
                files.insert(0, gen_shapes.HERE / "corpus/gs_static.vert")
            loops = (0, 1, 1, 1, 2)[variant % 5] if source.suffix == ".comp" else None
            row = {"candidate": layout_stats(candidate, files, env, loops)}
            if reference:
                row["reference"] = layout_stats(reference, files, env, loops if reference == candidate else None)
                if reference == candidate and row["reference"] != row["candidate"]:
                    raise ValueError(f"{name}: same compiler produced different results")
            if source.suffix == ".comp":
                run = subprocess.run([candidate, "--replay-compute-wave", source], env=env,
                                     capture_output=True, check=True, text=True, timeout=90)
                lines = run.stdout.splitlines()
                if len(lines) != 2:
                    raise ValueError(f"{name}: incomplete wave replay")
                for first, line in zip((0, 32), lines):
                    index, *words = line.split()
                    image = [(37 * i) % 213 for i in range(64)] + [0xa5a5a5a5] * 64
                    for lane in range(first, first + 32):
                        image[lane + 64] = gen_shapes.expected_word(lane, depth, variant, salt)
                    observed = [int(w, 16) for w in words]
                    if int(index) != first or observed != image:
                        raise ValueError(f"{name}: wave {first // 32} SSBO mismatch, expected {image}, got {observed}")
                row["memory_sha256"] = hashlib.sha256(run.stdout.encode()).hexdigest()
            rows[name] = row
    result = {"cases": rows, "candidate_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256(gen_shapes.MANIFEST.read_bytes()).hexdigest()}
    if reference:
        result["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
    if output:
        output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(rows)} mixed-stage shapes, {sum('memory_sha256' in r for r in rows.values())} compute replays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.mixed:
        return mixed(args.candidate.resolve(), args.reference.resolve() if args.reference else None,
                     args.json, args.quick)
    if not args.reference or not args.json or args.quick:
        parser.error("the original GLSL comparison requires two compilers and --json")
    manifest = {*SINGLES, *PAIRS, *(name + "_ref" for name in PAIRS)}
    sources = sorted(Path(__file__).with_name("shapes").glob("*.comp"))
    if {source.stem for source in sources} != manifest:
        raise ValueError("reference shape manifest differs")
    binaries = [binary.resolve() for binary in (args.reference, args.candidate)]
    hashes = [hashlib.sha256(binary.read_bytes()).hexdigest() for binary in binaries]
    rows = {}
    for source in sources:
        old, new = [capture(binary, source) for binary in binaries]
        if old["memory"] != new["memory"] or (hashes[0] == hashes[1] and old != new):
            raise ValueError(f"{source}: compiler difference in replay or identical-binary control")
        rows[source.stem] = dict(input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                 reference=old, candidate=new)
    args.json.write_text(json.dumps(dict(binary_sha256=hashes, cases=rows), indent=2) + "\n")
    print(f"{len(rows)} shapes agree on all 64 invocation images")


if __name__ == "__main__":
    main()
