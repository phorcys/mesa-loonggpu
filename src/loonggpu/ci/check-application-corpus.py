#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check captured linked programs against the pinned application corpus."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def check_file(path, expected):
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        return str(exc)
    if actual != expected:
        return f"{path}: expected {expected}, got {actual}"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", choices=["glmark2", "vkmark"])
    parser.add_argument("capture", type=Path,
                        help="directory containing one subdirectory per program")
    args = parser.parse_args()
    manifest = Path(__file__).with_name("lg200-application-corpus.json")
    corpus = json.loads(manifest.read_text())
    if corpus["schema_version"] != 1:
        parser.error("unsupported corpus version")

    failures = []
    for name, program in corpus[args.app]["programs"].items():
        directory = args.capture / name
        if args.app == "glmark2":
            files = {"program.vert": "vertex_sha256", "program.frag": "fragment_sha256"}
        else:
            # One LF-terminated line per observed state field in manifest order.
            files = {"module-0.spv": "vertex_sha256", "module-1.spv": "fragment_sha256",
                     "state.txt": "state_sha256"}
        for filename, field in files.items():
            error = check_file(directory / filename, program[field])
            if error:
                failures.append(error)
    if failures:
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"{args.app}: verified {len(corpus[args.app]['programs'])} linked requests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
