# SPDX-License-Identifier: MIT
"""Inventory selected split heads and retirement blocks in the packed layout."""
from bisect import bisect_left
from collections import defaultdict
import re


ALGEBRA = {'s_and_b32', 's_andn2_b32', 's_or_b32', 's_xor_b32', 's_not_b32', 's_wqm_b32'}


def scalar_word(operand):
    if operand == 'scc128':
        return 'scc'
    match = re.fullmatch(r'[ps](\d+)', operand)
    return match[1] if match else None


def physical_blocks(body, table):
    """Match the layout against the encoder's row, PJ2 and physical write set."""
    totals = re.match(r'(\d+) blocks, (\d+) instructions\) ---\n', table)
    if not totals:
        raise ValueError('missing final encoder row counts')
    table = table[totals.end():]
    blocks = {}
    fills = set()
    machine = re.findall(r'^BB(\d+):\n((?:   [^\n]+\n)*)', body, re.M)
    row_group = re.compile(r'BB(\d+):\n((?: +\d+  [^\n]+\n)*)')
    offset = 0
    for block, listing in machine:
        rows = row_group.match(table, offset)
        if not rows:
            raise ValueError(f'missing encoder rows for BB{block}')
        physical, fields = rows.groups()
        offset = rows.end()
        if block != physical or int(block) != len(blocks):
            raise ValueError('layout and encoder block order differ')
        ins = []
        for text, line in zip(listing.splitlines(), fields.splitlines(), strict=True):
            index, opname, selector, writes = line.split()
            asm = text.strip().split(' = ')[-1]
            op = asm.split()[0].rstrip(',')
            if int(index) != len(ins) or op != opname:
                raise ValueError(f'layout and encoder disagree at BB{block}: {line}')
            args = asm[len(op):].split(' [')[0].split(', pj2:')[0].strip().split(', ')
            gate = selector.removeprefix('pj2=')
            gate_word = None if gate == '-' else str(124 + int(gate.removeprefix('p')))
            dst = writes.removeprefix('writes=').strip(',').split(',')
            if '[gate-fill]' in text:
                fills.add((int(block), int(index)))
            ins.append((op, args, gate_word, [d for d in dst if d]))
        blocks[int(block)] = ins
    if tuple(map(int, totals.groups())) != (len(blocks), sum(map(len, blocks.values()))):
        raise ValueError('incomplete layout or encoder trace')

    preds = defaultdict(set)
    for block, instructions in blocks.items():
        op, args = instructions[-1][:2] if instructions else ('', [])
        if op in ('b', 'cb', 'czb'):
            preds[int(args[-1], 0)].add(block)
        if op not in ('b', 'exit') and block + 1 in blocks:
            preds[block + 1].add(block)
    return blocks, preds, fills


def predicate_consumers(blocks, preds):
    """Find possible packed PJ2/select readers of each definition, through
    scalar copies. Walk all incoming edges, including loop back edges. Keep
    each source position so ambiguous joins remain visible in the inventory."""
    writes = defaultdict(list)
    for block, instructions in blocks.items():
        for index, (_, _, _, destinations) in enumerate(instructions):
            for word in destinations:
                writes[block, word].append(index)

    incoming = {}
    def sources(block, index, word):
        positions = writes[block, word]
        before = bisect_left(positions, index)
        if before:
            return [(block, positions[before - 1])]
        key = block, word
        if key not in incoming:
            definitions = set()
            visited = set()
            work = list(preds[block])
            while work:
                pred = work.pop()
                if pred in visited:
                    continue
                visited.add(pred)
                ends = writes[pred, word]
                if ends:
                    definitions.add((pred, ends[-1]))
                else:
                    work.extend(preds[pred])
            incoming[key] = sorted(definitions)
        return incoming[key]

    users = defaultdict(list)
    reads = []
    for block, instructions in blocks.items():
        for index, (op, args, gate, _) in enumerate(instructions):
            if gate is not None:
                reads.append((block, index, 'pj2', gate))
            if op == 'v_select_b32':
                reads.append((block, index, 'select', scalar_word(args[-1])))

    # Follow bitwise inputs only once the result reaches a predicate reader.
    # Integer address arithmetic can share the very same scalar opcodes.
    inputs = {}
    while reads:
        block, index, role, word = reads.pop()
        if word is None:
            continue
        seen = set()
        work = list(sources(block, index, word))
        while work:
            where = work.pop()
            if where in seen:
                continue
            seen.add(where)
            users[where].append((block, index, role))
            origin, row = where
            producer, operands = blocks[origin][row][:2]
            if producer != 's_mov_b32' and producer not in ALGEBRA:
                continue
            if where not in inputs:
                words = {word for arg in operands if (word := scalar_word(arg)) is not None}
                inputs[where] = {pos for word in words for pos in sources(origin, row, word)}
                if producer in ALGEBRA:
                    reads.extend((origin, row, 'bitmap', word) for word in words)
            if producer == 's_mov_b32':
                work.extend(inputs[where])
    return users, inputs


def branch_inputs(site, blocks, preds):
    """Local producers of the actual wave branches. A comparison consumes its
    gate and produces a ballot; its numeric data inputs belong to the expression.
    One unambiguous forward edge can carry a word from the head to retirement.
    Preserve all other candidate ops for accounting of sibling gates and WQM."""
    scope = sorted({b['block'] for b in site['header'] + site['retirement']})
    ends = {}
    dependencies = {}
    roots = []
    for block in scope:
        incoming = preds[block]
        parent = next(iter(incoming)) if len(incoming) == 1 else None
        state = ends.get(parent, {}).copy()
        for i, (op, args, gate, writes) in enumerate(blocks[block]):
            here = (block, i)
            if op in ('cb', 'czb'):
                word = scalar_word(args[0])
                if word is None:
                    raise ValueError(f'expected a wave condition at {here}')
                roots.append((here, state.get(word)))
            if op.startswith('v_cmp'):
                inputs = [gate]
            elif op in ALGEBRA or op == 's_mov_b32':
                inputs = [scalar_word(arg) for arg in args]
            else:
                inputs = []
            dependencies[here] = [state[w] for w in inputs if w in state]
            for word in writes:
                state[word] = here
        ends[block] = state

    seen = set()
    pending = [definition for _, definition in roots if definition is not None]
    while pending:
        definition = pending.pop()
        if definition not in seen:
            seen.add(definition)
            pending.extend(dependencies[definition])
    constructors = {pos for pos in seen
                    if blocks[pos[0]][pos[1]][0] in ALGEBRA or blocks[pos[0]][pos[1]][0].startswith('v_cmp')}
    return dict(branches=[dict(at=pos, source=source) for pos, source in roots],
                reaching=sorted(seen),
                constructors=sorted(constructors))


def attribute_mask_rows(sites, blocks, inputs, fills):
    """Trace a physical fill or a derived bitmap to the nearest split constructors
    on each reaching-definition chain. Joins and backedges may give a row
    multiple origins. Preserve them rather than choosing a predecessor."""
    roots = defaultdict(list)
    for owner, site in enumerate(sites):
        site['derived_mask_rows'] = []
        for pos in site['local_mask_rows']:
            if pos not in fills:
                roots[pos].append(owner)

    for pos in sorted(inputs):
        block, index = pos
        op = blocks[block][index][0]
        if pos in roots or (pos not in fills and op not in ALGEBRA):
            continue
        anchors = set()
        seen = {pos}
        work = list(inputs[pos])
        while work:
            parent = work.pop()
            if parent in roots:
                anchors.add(parent)
            elif parent not in seen:
                seen.add(parent)
                work.extend(inputs.get(parent, ()))
        owners = sorted({owner for anchor in anchors for owner in roots[anchor]})
        for owner in owners:
            sites[owner]['derived_mask_rows'].append(dict(
                at=pos, op=op, sources=sorted(anchors),
                sites=[(sites[i]['kind'], sites[i]['nir']) for i in owners]))


def split_sites(trace):
    stages = trace.split('--- layout ---\n')
    results = []
    for prelude, layout in zip(stages, stages[1:]):
        # The compiler can retry selection. Refuse to attribute a layout to
        # an ambiguous plan, even if the competing plans have the same size.
        plans = []
        for m in re.finditer(r'^shape census: ifs=(\d+) loops=(\d+)\n', prelude, re.M):
            selection = prelude[m.end():].split('lco: cfg b0 ', 1)[0]
            heads = [(kind, int(header), int(retire)) for kind, header, retire in
                     re.findall(r'^divergent (if) bb(\d+) .* retire=(-?\d+)$',
                                selection, re.M)]
            loops = [(kind, int(header), int(retire)) for kind, header, retire in
                     re.findall(r'^divergent (loop) bb(\d+) break=b(\d+) ', selection, re.M)]
            if (len(heads), len(loops)) != tuple(map(int, m.groups())):
                raise ValueError('selected split sites differ from the control-flow plan')
            plans.append(heads + loops)
        if not plans or any(plan != plans[0] for plan in plans):
            raise ValueError('missing or ambiguous split plan for final layout')

        body, table = layout.split('--- lco pj2 (', 1)
        blocks, preds, fills = physical_blocks(body, table)
        consumers, inputs = predicate_consumers(blocks, preds)
        by_origin = defaultdict(list)
        for machine, origin, body in re.findall(
                r'^; BB(\d+) selected from NIR b(\d+)\nBB\1:\n((?:   [^\n]+\n)*)',
                body, re.M):
            # Preserve full operands, including PJ2, plus a unique final
            # instruction location. These block-local totals also include
            # ordinary integer bitwise operations sharing a split block.
            instructions = []
            for i, line in enumerate(body.splitlines()):
                text = line.strip()
                op = text.split(' = ')[-1].split()[0].rstrip(',')
                if (op.startswith('v_cmp') or op in ALGEBRA or op in ('cb', 'czb') or '[gate-fill]' in text):
                    readers = consumers.get((int(machine), i), ())
                    instructions.append(dict(index=i, op=op, text=text,
                                             predicate_consumers=sorted(set(readers))))
            by_origin[int(origin)].append(dict(block=int(machine), instructions=instructions))
        sites = []
        for kind, header, retire in plans[0]:
            if header not in by_origin or (retire >= 0 and retire not in by_origin):
                raise ValueError(f'missing final block for {kind} NIR b{header} / b{retire}')
            sites.append(dict(kind=kind, nir=header, header=by_origin[header],
                              retirement=by_origin[retire] if retire >= 0 else []))
        for site in sites:
            branch = branch_inputs(site, blocks, preds)
            site['branch_inputs'] = branch
            rows = set(branch['constructors'])
            for owner in site['header'] + site['retirement']:
                for instr in owner['instructions']:
                    if instr['predicate_consumers']:
                        rows.add((owner['block'], instr['index']))
            site['local_mask_rows'] = sorted(rows)
        attribute_mask_rows(sites, blocks, inputs, fills)
        results.append(sites)
    return results
