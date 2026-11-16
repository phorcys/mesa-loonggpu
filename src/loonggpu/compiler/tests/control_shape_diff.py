# SPDX-License-Identifier: MIT
"""Replay the named control shapes against their frozen compiler observations."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent


def run(binary, *ids, trace=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith('LCO_')}
    if trace:
        env['LCO_DUMP_PASS_IR'] = 'all'
    return subprocess.run([binary, *ids], capture_output=True, text=True,
                          env=env, check=True, timeout=90)


def observations(lines):
    results = {}
    for line in lines:
        case, instructions, sgprs, vgprs, memory = line.split()
        if case in results or not re.fullmatch('[0-9a-f]{512}', memory):
            raise ValueError(f'{case}: duplicate case or missing memory observations')
        digest = hashlib.sha256(bytes.fromhex(memory)).hexdigest()
        results[case] = (int(instructions), int(sgprs), int(vgprs), digest)
    return results


def compare(expected, actual):
    if actual.keys() != expected.keys():
        raise ValueError(f'missing {expected.keys() - actual.keys()}, extra {actual.keys() - expected.keys()}')
    for case, reference in expected.items():
        if actual[case][-1] != reference[-1]:
            raise ValueError(f'{case}: allocated MIR differs from frozen memory')
        if actual[case][:3] != reference[:3]:
            print(f'{case}: instructions/SGPR/VGPR {reference[:3]} -> {actual[case][:3]}')


def phase_hashes(dump):
    phases = []
    for label, body in re.findall(r'^--- (.+?) ---\n(.*?)(?=^--- |\Z)', dump,
                                  flags=re.M | re.S):
        canonical = '\n'.join(' '.join(line.split()) for line in body.splitlines() if line.strip())
        phases.append((label, hashlib.sha256(canonical.encode()).hexdigest()))
    if not phases or phases[0][0] != 'select' or phases[-1][0] != 'layout':
        raise ValueError('incomplete pass trace')
    return phases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--json', type=Path, help='write frozen and observed values by shape')
    parser.add_argument('--freeze', action='store_true',
                        help='record from the separately built reference compiler')
    args = parser.parse_args()
    binary = args.binary.resolve()
    lines = run(binary).stdout.splitlines()
    actual = observations(lines)
    if len(actual) != 200:
        raise ValueError(f'expected 200 cases, got {len(actual)}')

    manifest = HERE / 'control-shapes.tsv'
    if args.freeze:
        with manifest.open('w') as out:
            print('case', 'instructions', 'sgprs', 'vgprs', 'memory_sha256', sep='\t', file=out)
            for case, values in sorted(actual.items()):
                print(case, *values, sep='\t', file=out)
    expected = {}
    for line in manifest.read_text().splitlines()[1:]:
        case, instructions, sgprs, vgprs, digest = line.split('\t')
        if case in expected:
            raise ValueError(f'duplicate manifest entry {case}')
        expected[case] = (int(instructions), int(sgprs), int(vgprs), digest)
    compare(expected, actual)
    # A substitution must fail even if the runner still reports 200 successes.
    for broken in (lines[:-1], lines[:-1] + [lines[0]]):
        try:
            compare(expected, observations(broken))
        except ValueError:
            continue
        raise ValueError('a missing or duplicated case passed')

    # Twenty traces spanning each dimension, including a four-level break/store.
    cases = [f'd{1 + n % 5}-l{1 + n // 10}-e{(n + n // 5) % 5}-i{(n // 5) % 2}-s{n % 2}'
             for n in range(20)]
    traces = {}
    for case in cases:
        command = run(binary, case, trace=True)
        compare({case: expected[case]}, observations(command.stdout.splitlines()))
        traces[case] = phase_hashes(command.stderr)
    trace_file = HERE / 'control-shapes-passes.tsv'
    if args.freeze:
        with trace_file.open('w') as out:
            print('case', 'phase', 'normalized_ir_sha256', sep='\t', file=out)
            for case, phases in traces.items():
                for name, digest in phases:
                    print(case, name, digest, sep='\t', file=out)
    reference = {}
    for line in trace_file.read_text().splitlines()[1:]:
        case, phase, digest = line.split('\t')
        reference.setdefault(case, []).append((phase, digest))
    if reference.keys() != traces.keys():
        raise ValueError('reference case set differs from traced case set')
    for case in traces:
        if reference[case] != traces[case]:
            print(f'{case}: first changed pass or boundary',
                  next((p[0] for i, p in enumerate(traces[case])
                        if i >= len(reference[case]) or reference[case][i] != p), 'end'))
    if args.json:
        fields = ("instructions", "sgprs", "vgprs", "memory_sha256")
        rows = {case: {"reference": dict(zip(fields, expected[case])),
                       "candidate": dict(zip(fields, actual[case]))} for case in sorted(actual)}
        args.json.write_text(json.dumps(rows, indent=2) + "\n")
    print(f'{len(actual)} memory snapshots and {len(traces)} pass traces checked')


if __name__ == '__main__':
    main()
