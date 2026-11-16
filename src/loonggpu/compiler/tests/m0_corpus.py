# SPDX-License-Identifier: MIT
"""Check every frozen program for spill or scratch regressions."""

import argparse
from collections import Counter
import csv
import json
import os
import re
from pathlib import Path
import subprocess

import lco_metrics
from m0_split_sites import split_sites
from m0_cpipe import MERGES, loop_compare_words, merge_words


# These programs each have a source-level comparison in both-arm regions.
# Count the two constructed masks per header. Installs and entry captures are
# moves and carry results are secondary definitions of data instructions.
DIAMONDS = {'if_else@shapes': 1, 'nested_if@shapes': 2, 'nested_merge@shapes': 2,
            'join_with_stores@shapes': 1, 'texture_if_else': 1}


def check_layout(name, layout):
    if name == 'nested_merge@shapes':
        leaves = re.findall(r'^   (v\d+) = .* \[merge-arm\]$', layout, re.M)
        if len(leaves) != 3 or len(set(leaves)) != 1 or '[phi-transfer]' in layout or '[gate-fill]' in layout:
            raise ValueError(f'{name}: expected three gated producers of one word with no transfers')
    if name == 'texture_if_else' and ' = s_wqm_b32 ' in layout:
        raise ValueError('explicit LOD alone should use exact fragment coverage')
    if name == 'basic':
        if ' = s_wqm_b32 ' not in layout:
            raise ValueError('implicit LOD requires helper coverage')
        extracts = re.findall(r'^   s\d+ = s_bfe_u32 (.*)$', layout, re.M)
        if len(extracts) != 2 or len(set(extracts)) != 2:
            raise ValueError(f'{name}: expected two distinct bitfield extracts, got {extracts}')
    if name == 'per_lane_break@shapes.comp':
        heads = [b for b in re.split(r'^BB\d+:$', layout, flags=re.M)
                 if ' = v_cmp_imm_gt_u32 ' in b]
        if len(heads) != 1:
            raise ValueError(f'{name}: missing or ambiguous per-lane break')
        defs = re.findall(r'^   (p\d+) = (\w+) ([^\n]+)', heads[0], re.M)
        if (len(defs) != 2 or defs[0][1] != 'v_cmp_imm_gt_u32' or
                defs[1][1] != 's_andn2_b32' or defs[1][2].split(', ')[1] != defs[0][0] or
                f'   czb {defs[0][0]},' not in heads[0]):
            raise ValueError(f'{name}: break and continuing paths must share the gated comparison: {defs}')
    if name in DIAMONDS:
        headers = 0
        for block in re.split(r'^BB\d+:$', layout, flags=re.M):
            definitions = re.findall(r'^   (p\d+) = (\w+) (.*)$', block, re.M)
            constructors = [(dst, op, args) for dst, op, args in definitions if 'mov' not in op]
            if not any(op.startswith('v_cmp') for _, op, _ in constructors):
                continue
            if len(constructors) != 2:
                raise ValueError(f'{name}: expected two mask constructors, got {constructors}')
            (then, cmp_op, _), (_, else_op, operands) = constructors
            if (not cmp_op.startswith('v_cmp') or else_op != 's_andn2_b32'
                    or operands.split(', ')[1] != then or f'   czb {then},' not in block):
                raise ValueError(f'{name}: mismatched then/else mask construction')
            headers += 1
        if headers != DIAMONDS[name]:
            raise ValueError(f'{name}: checked {headers} divergent regions, expected {DIAMONDS[name]}')


def check_merges(compiler, env):
    tests = Path(__file__).parent
    for name in MERGES:
        source = (tests if name.startswith('m0_') else tests / 'shapes') / (name + '.comp')
        run = subprocess.run([compiler, '--stats-json', source], env=env, check=True,
                             capture_output=True, text=True, timeout=60)
        layout, = final_layouts(run.stderr)
        asm = '\n'.join(layout)
        if name == 'fallthrough_merge':
            load = re.search(r'(v\d+) = load_v_buff_b32 ', asm)
            if not load or not re.search(rf'{load[1]} = v_mul_imm_i32 {load[1]}, .*\[merge-update\]', asm):
                raise ValueError(f'{name}: inherited word did not receive the gated update')
        elif name == 'join_with_stores':
            arms = re.findall(r'(v\d+) = v_\w+ [^\n]*pj2:p(\d) \[merge-arm\]', asm)
            if len(arms) != 2 or arms[0][0] != arms[1][0] or arms[0][1] == arms[1][1]:
                raise ValueError(f'{name}: missing gated definitions of one VGPR: {arms}')
        elif name == 'm0_merge_select':
            if asm.count('v_select_b32 ') != 1 or '[merge-select]' not in asm:
                raise ValueError(f'{name}: expected one select of the two parent words')
        elif '[merge-update]' in asm:
            raise ValueError(f'{name}: overwrote the independently live parent word')
        if name != 'm0_merge_live' and '[phi-transfer]' in asm:
            raise ValueError(f'{name}: residual edge transfer')
        replay = subprocess.run([compiler, '--replay-compute-wave', source], env=env,
                                capture_output=True, text=True, check=True, timeout=60)
        for first, row in zip((0, 32), replay.stdout.splitlines(), strict=True):
            start, *data = row.split()
            if int(start) != first or [int(word, 16) for word in data] != merge_words(name, first, 32)[1]:
                raise ValueError(f'{name}: wrong merged SSBO at wave {first}')


def final_layouts(trace):
    layouts = []
    current = None
    for line in trace.splitlines():
        if line == '--- layout ---':
            current = []
            layouts.append(current)
        elif line.startswith(('--- ', '   asm[', '   code[')):
            current = None
        elif current is not None and line.startswith('   '):
            current.append(line.strip())
    return layouts


def check_transfers(name, row, layout):
    counts = Counter()
    physical = r'[sp]12[4-7]'
    for line in layout:
        defs, _, rhs = line.rpartition(' = ')
        opcode = rhs.split()[0].rstrip(',')
        operands = rhs[len(opcode):].strip().split(', pj2:', 1)[0].split(' [', 1)[0]
        counts['vector_selects'] += opcode == 'v_select_b32'
        if '[entry-capture]' in line:
            if opcode != 's_mov_b32' or operands != 'p124':
                raise ValueError(f'{name}: invalid launch capture {line}')
            counts['entry_captures'] += 1
        if '[gate-fill]' in line:
            if opcode != 's_mov_b32' or not re.fullmatch(physical, defs):
                raise ValueError(f'{name}: invalid gate fill {line}')
            counts['gate_fill_moves'] += 1
        if '[phi-transfer]' in line:
            if not defs or not re.fullmatch(r'[vs]_mov(?:_imm)?_b32', opcode):
                raise ValueError(f'{name}: invalid phi transfer {line}')
            counts['phi_transfer_words'] += len(defs.split(', '))
        dst = re.fullmatch(r'[sp](\d+)', defs)
        if (opcode == 's_mov_b32' and dst and int(dst[1]) < 102 and
                re.fullmatch(physical, operands) and '[entry-capture]' not in line):
            counts['predicate_saves'] += 1
        if re.match(r'[vs]_mov', opcode) and re.search(r'\b' + physical + r'\b', defs + ' ' + operands):
            counts['mask_moves'] += 1
    counts['instructions'] = len(layout)
    for key in ('instructions', 'vector_selects', 'entry_captures', 'phi_transfer_words',
                'gate_fill_moves', 'predicate_saves'):
        if counts[key] != row[key]:
            raise ValueError(f"{name} stage {row['stage']}: layout {key} {counts[key]}, stats {row[key]}")
    return counts['mask_moves']


def check_break_waves(name, compiler, files, env, expected_layouts):
    two_breaks = name in ('two_breaks@shapes', 'two_breaks_ref@shapes')
    result = subprocess.run([compiler, '--replay-compute-wave', *files], env=env,
                            capture_output=True, text=True, timeout=60, check=True)
    if final_layouts(result.stderr) != expected_layouts:
        raise ValueError(f'{name}: wave replay used a different final program')
    for first, line in zip((0, 32), result.stdout.splitlines(), strict=True):
        start, *actual = line.split()
        words = [37 * i % 213 for i in range(64)] + [0xa5a5a5a5] * 64
        for lane in range(first, first + 32):
            x, y = lane % 8, lane // 8
            acc = x * 16 + y
            for _ in range(3 + (x & 3) + (y & 1)):
                acc = 5 * acc + 3
                if two_breaks:
                    if acc > 500:
                        break
                    acc ^= 0x33
                    if acc < 40 and x % 2 == 0:
                        break
                    acc += 7
                else:
                    if acc > 300:
                        break
                    acc ^= 0x5a
            words[lane] = acc
        if int(start) != first or [int(w, 16) for w in actual] != words:
            raise ValueError(f'{name}: incorrect destinations for wave at {first}')


def check_loop_comparisons(compiler, env):
    source = Path(__file__).with_name('m0_loop_compare.comp')
    run = subprocess.run([compiler, '--stats-json', source], env=env, capture_output=True,
                         text=True, timeout=60, check=True)
    stage, = split_sites(run.stderr)
    site, = stage
    ballot = check_continue_pair(source.name, site)
    # The accumulator updates in this fixture are the body of the loop.
    # Both must use the final comparison's physical gate on the forward edge.
    slot = re.match(r'p(12[4-7]) = ', ballot['text'])
    gates = re.findall(r'^   v\d+ = v_mad_i32 [^,]+, [^,]+, [^,\n]+(?:, pj2:p([0-3]))?$',
                       run.stderr, re.M)
    if not slot or [int(g or 0) for g in gates] != [int(slot[1]) - 124] * 2:
        raise ValueError(f'{source.name}: accumulator gate differs from the continuing ballot')
    result = subprocess.run([compiler, '--replay-compute-wave', source], env=env,
                            capture_output=True, text=True, timeout=60, check=True)
    for first, line in zip((0, 32), result.stdout.splitlines(), strict=True):
        start, *actual = line.split()
        _, words = loop_compare_words(first, 32)
        if int(start) != first or [int(w, 16) for w in actual] != words:
            raise ValueError(f'{source.name}: wrong loop exit values for wave at {first}')


def check_continue_pair(name, site):
    ops = [i for b in site['header'] + site['retirement'] for i in b['instructions']
           if i['op'] not in ('cb', 'czb') and '[gate-fill]' not in i['text']]
    if (site['kind'] != 'loop' or len(ops) != 2 or
            any(not i['op'].startswith('v_cmp_') for i in ops)):
        raise ValueError(f'{name}: expected two loop comparisons, found {ops}')
    first = re.match(r'p(12[4-7]) = ', ops[0]['text'])
    selector = re.search(r', pj2:p([0-3])', ops[1]['text'])
    if not first or int(first[1]) - 124 != (int(selector[1]) if selector else 0):
        raise ValueError(f'{name}: second compare does not consume the first predicate: {ops}')
    return ops[-1]


def check_split_sources(name, sites):
    for site in sites:
        if name in DIAMONDS:
            if len(site['local_mask_rows']) > 2:
                raise ValueError(f'{name}: extra mask construction or fill at split b{site["nir"]}')
            for block in site['header']:
                siblings = [i for i in block['instructions'] if i['op'] == 's_andn2_b32']
                if not any(b != block['block'] and role == 'pj2' for i in siblings
                           for b, _, role in i['predicate_consumers']):
                    raise ValueError(f'{name}: no successor consumes the sibling gate')
        heads = {b['block'] for b in site['header']}
        inputs = site['branch_inputs']
        candidates = {(b['block'], i['index']): i['op']
                      for b in site['header'] + site['retirement'] for i in b['instructions']}
        constructors = [candidates[p] for p in inputs['constructors']]
        if name == 'discard_loop@shapes':
            if constructors != ['v_cmp_lt_i32']:
                raise ValueError(f'{name}: exact membership was rebuilt at the loop test')
            if not any(i['op'] == constructors[0] and
                       any(reader not in heads and role == 'pj2' for reader, _, role in i['predicate_consumers'])
                       for b in site['header'] for i in b['instructions']):
                raise ValueError(f'{name}: the continuing arm lost its exact predicate')
        if name == 'batch' and constructors != ['v_cmp_eq_i32']:
            raise ValueError(f'{name}: the integer shift mask reached the split: {constructors}')
        if name in ('two_breaks', 'two_breaks@shapes') and site['kind'] == 'if':
            if any(b not in heads for b, i in inputs['constructors']):
                raise ValueError(f'{name}: break re-computes the surviving partition')
            if not all(b['source'] for b in inputs['branches']):
                raise ValueError(f'{name}: wave branch has no reaching definition')
            if constructors[-1:] != ['s_andn2_b32'] or not all(
                    op.startswith('v_cmp') for op in constructors[:-1]):
                raise ValueError(f'{name}: invalid break partition: {constructors}')


def main(compiler, sites_json=None, check_split_budget=False):
    inventory = {}
    baseline = Path(__file__).with_name('m0-corpus-baseline.tsv')
    with baseline.open() as file:
        expected = {}
        for row in csv.DictReader((line for line in file if not line.startswith('#')), delimiter='\t'):
            expected.setdefault(row['name'], []).append(row)
    programs = dict(lco_metrics.programs())
    if programs.keys() != expected.keys():
        raise ValueError('corpus differs from the frozen program set')
    total = 0
    mask_moves = 0
    for name, files in programs.items():
        env = {k: v for k, v in os.environ.items()
               if not k.startswith('LCO_') or k == 'LCO_DAG_SCHEDULE'}
        env.update(lco_metrics.PER_PROGRAM_ENV['*'])
        env.update(lco_metrics.PER_PROGRAM_ENV.get(name, {}))
        env['MESA_SHADER_CACHE_DISABLE'] = 'true'
        env['LCO_TRACE_DIVIF'] = '1'
        env['LCO_DUMP_PJ2'] = '1'
        env['LCO_SHAPE_CENSUS'] = '1'
        env['LCO_DUMP_PASS_IR'] = 'layout'
        env['LCO_RA_VERIFY'] = 'values'
        result = subprocess.run([compiler, '--stats-json', *files], env=env, text=True,
                                capture_output=True, timeout=60)
        if result.returncode:
            raise ValueError(f'{name}: {result.stderr.strip()}')
        stages = [row for line in result.stdout.splitlines() if line.startswith('{')
                  and (row := json.loads(line))['event'] == 'result']
        check_layout(name, result.stderr)
        layouts = final_layouts(result.stderr)
        if name in ('per_lane_break@shapes.comp', 'two_breaks@shapes', 'two_breaks_ref@shapes'):
            check_break_waves(name, compiler, files, env, layouts)
        sites = split_sites(result.stderr)
        for group in sites:
            check_split_sources(name, group)
        if name == 'discard_loop@shapes':
            loop, = sites[0]
            if loop['kind'] != 'loop' or '[entry-capture]' not in result.stderr:
                raise ValueError(f'{name}: missing loop or launch capture after survivor folding')
        inventory[name] = {row['stage']: group for row, group in zip(stages, sites, strict=True)}
        if name in ('uniform_break@shapes.comp', 'per_lane_break@shapes'):
            loop, = sites[0]
            check_continue_pair(name, loop)
        if name == 'uniform_break@shapes.comp':
            check_loop_comparisons(compiler, env)
            check_merges(compiler, env)
        if name == 'per_lane_break@shapes.comp':
            head, = [site for site in sites[0] if site['kind'] == 'if']
            retire = [i for b in head['retirement'] for i in b['instructions']]
            if [i['op'] for i in retire] != ['czb']:
                raise ValueError(f'{name}: break must publish the existing sibling partition: {retire}')
        if len(layouts) != len(stages):
            raise ValueError(f'{name}: expected {len(stages)} final layouts, got {len(layouts)}')
        reference = expected[name]
        requested = sorted((lco_metrics.GRAPHICS_STAGES | {'.comp': 5})[Path(f).suffix]
                           for f in files)
        if ([r['stage'] for r in stages] != requested or [int(r['stage']) for r in reference] != requested
                or any(r['status'] for r in stages)):
            raise ValueError(f'{name}: missing or failed shader stage')
        for row, frozen, layout in zip(stages, reference, layouts):
            mask_moves += check_transfers(name, row, layout)
            resources = ('ir_spill_loads', 'ir_spill_stores', 'scratch_bytes_per_invocation', 'shared_bytes', 'sgpr', 'vgpr')
            for key in resources:
                if row[key] > int(frozen[key]):
                    raise ValueError(f"{name} stage {row['stage']}: {key} {frozen[key]} -> {row[key]}")
        total += sum(row['instructions'] for row in stages)
    if total > 18991 * 1.01 or mask_moves > 131:
        raise ValueError(f'M0 corpus exceeds its budget: {total} instructions, {mask_moves} mask moves')
    masks = Counter()
    inclusive = Counter()
    excess = []
    for name, stages in inventory.items():
        for stage, sites in stages.items():
            for site in sites:
                count = len(site['local_mask_rows'])
                masks[count] += 1
                attributed = set(site['local_mask_rows'])
                attributed.update(row['at'] for row in site['derived_mask_rows'])
                inclusive[len(attributed)] += 1
                if len(attributed) > 2:
                    excess.append(f"{name} stage {stage} {site['kind']} b{site['nir']}: "
                                  f"{len(attributed)} ({count} local)")
    if sites_json:
        sites_json.write_text(json.dumps(inventory, indent=2) + '\n')
    print(f'{len(programs)} programs, {total} instructions, {mask_moves} physical mask moves')
    print(f'{sum(masks.values())} splits, local mask instruction histogram: {dict(sorted(masks.items()))}')
    print(f'Including derived bitmaps and gate fills: {dict(sorted(inclusive.items()))}')
    if check_split_budget and excess:
        raise SystemExit('Split sites exceeding two attributed mask instructions:\n' + '\n'.join(excess))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiler')
    parser.add_argument('--sites-json', type=Path)
    parser.add_argument('--check-split-budget', action='store_true',
                        help='fail if a split exceeds two mask instructions including derived bitmaps and gate fills')
    args = parser.parse_args()
    main(args.compiler, args.sites_json, args.check_split_budget)
