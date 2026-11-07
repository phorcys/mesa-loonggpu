# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
"""Bind the reference's assembly operands to active codec fields at build time."""

from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "isa"))
from gen_lg200_isa import parse_isa


def operand_fields(row, fields, roles):
    name = row['mnemonic']
    # ALU syntax orders the result, J, K, A, then any carry result. An emit
    # has a vector index in place of a destination. SOP-IMM compares may
    # have an implied SCC destination. Literal SCC is handled by the caller.
    if name.startswith(('s_', 'v_')) and '.sm.' not in name:
        order = ('VD8', 'VJ8', 'GJ11', 'GJ8', 'RJ8', 'GK11', 'RK8',
                 'GA11', 'RA8', 'IJ32', 'IK32')
        if 'VD8' in fields:
            order += ('RD8',)
        else:
            order = ('RD8',) + order
        return [f for f in order if f in fields]

    store = name.startswith('store.')
    if '.buff.' in name and not name.startswith('load.s.'):
        bindings = dict(dst='VD8', data='VJ8' if store else 'VD8', addr='VQ8',
                        desc='RK8' if store else 'RJ8',
                        soffset='RA8' if store else 'RK8', offset='UO12')
    elif '.flat.' in name and not name.startswith('load.s.'):
        bindings = dict(dst='VD8', data='VJ8' if store else 'VA8',
                        addr='VK8' if store else 'VJ8', base='RA8' if store else 'RK8')
    elif name.startswith('load.s.'):
        bindings = dict(dst='RD8', desc='RJ8', base='RJ8', soffset='GK8', offset='UO20')
    elif '.sm.' in name:
        bindings = dict(dst='VD8', data='VJ8' if store else 'VK8',
                        addr='VK8' if store else 'VJ8', vj='VJ8', vk='VK8',
                        swap='VK8', compare='VA8', sbase='RJ8', offset='UO8',
                        index='VJ8', vsrc='VK8')
    elif name.startswith('sio'):
        dest = 'VD8' if 'VD8' in fields else 'VJ8'
        imm = next((f for f in ('IA16', 'IJ16', 'IK16') if f in fields), None)
        bindings = dict(stream='M.sioid1', dst=dest, data=dest, channel='VA8',
                        record='VK8', slot='VJ8' if dest == 'VD8' else 'VK8',
                        base=imm, id=imm)
    elif 'M.dmask4' in fields:
        image = next(f for f in ('RA8', 'RK8', 'RK9') if
                     f in fields and (f != 'RA8' or store))
        bindings = dict(dst='VD8', data='VJ8' if store else 'VD8',
                        coord='VK8' if store else 'VJ8', image=image, sampler='RA8')
    else:
        bindings = dict(disp='IO32', cond='GJ8', base='GJ8', dst='RD8',
                        link='RD8', target='RJ8', selector='IJ32', control='IJ32',
                        srecord='RA8', position='X2_23')
    return [bindings[r] for r in roles]


MODIFIERS = {
    'mod': 'M.mod2', 'clmp': 'M.clmp1', 'pj': 'PJ2', 'offen': 'M.offen1',
    'idxen': 'M.idxen1', 'bl1': 'M.bl11', 'bl2': 'M.bl21', 'un': 'M.un1',
    'na': 'M.na1', 'rsz': 'M.rsz1', 'dmask': 'M.dmask4', 'chan': 'M.chan12',
    'channum': 'M.channum12', 'x0': 'X0_1', 'x1': 'X1_8',
}


def recipe(row):
    fields = {re.sub(r'x\d+$', '', f.split('@')[0])
              for f in row['layout'].split(';')}
    # The generic s_cmp.imm row declares two assembly inputs in print-ignored
    # positions. Read them for display without exposing an encoder accessor.
    display_fields = {}
    if row['mnemonic'] == 's_cmp.imm':
        for spec in row['inactive_layout'].split(';'):
            match = re.fullmatch(r'(RJ8|IK32)@INST_(LO|HI)\[(\d+):(\d+)\]', spec)
            if not match:
                raise ValueError(f'unexpected scalar compare layout {spec}')
            name, half, high, low = match.groups()
            display_fields[name] = (half, int(low), int(high) - int(low) + 1)
    tokens = row['syntax'].replace(',', '').split()
    gate = tokens[0] == '@pN'
    if gate:
        tokens.pop(0)
        if 'PJ2' not in fields:
            raise ValueError('prefix requires PJ2')
    if tokens.pop(0) != row['mnemonic']:
        raise ValueError('wrong mnemonic')
    args = []
    for token in tokens:
        role = token.strip('[]') if token.startswith('[') else token
        if role.split('(')[0] in MODIFIERS or role in ('scc', 'domains'):
            continue
        match = re.fullmatch(r'[sv]\[(\w+):\1\+(\d+)\]', role)
        args.append(match[1] if match else
                    {'vaddr': 'addr', 'vdata': 'data', 'vdst': 'dst', 'sdst': 'dst'}.get(role, role))
    operands = iter(operand_fields(row, fields | display_fields.keys(), args))
    result = []
    for token in tokens:
        optional = token.startswith('[')
        token = token[1:-1] if optional else token
        key = token.split('(')[0]
        width = 1
        label = ''
        if key in MODIFIERS:
            field = MODIFIERS[key]
            label = key
            kind = 'PJ' if key == 'pj' else 'MOD' if '(' in token else 'FLAG'
        elif token in ('scc', 'domains'):
            field = None
            kind = token.upper()
        else:
            field = next(operands)
            width_match = re.search(r'\+(\d+)\]', token)
            width = int(width_match[1]) + 1 if width_match else 1
            if token == 'stream':
                kind = 'STREAM'
            elif token == 'disp':
                kind = 'SIGNED'
            elif token == 'position':
                kind = 'DECIMAL'
            elif field.startswith('V'):
                kind = 'VECTOR'
            elif field.startswith(('R', 'G')):
                # Only general-source operands use the inline table.
                kind = 'SELECTOR' if (field.startswith('G') or
                    (field in ('RA8', 'RK8', 'RJ8') and row['mnemonic'].startswith('s_')) or
                    token == 'soffset') else 'SCALAR'
            else:
                kind = 'HEX'
        if field and field not in fields and field not in display_fields:
            raise ValueError(f'{token} requires inactive {field}')
        ident = 'LG200_FIELD_' + field.upper().replace('.', '_') if field else 'LG200_FIELD_COUNT'
        raw = display_fields.get(field, ('LO', 0, 0))
        result.append((ident, 'PRINT_' + kind, width, int(optional), label, raw))
    if next(operands, None) is not None:
        raise ValueError('unused positional operand')
    return gate, tuple(result)


def main(path):
    recipes = {}
    rows = []
    _, instructions, _ = parse_isa(path)
    for row in instructions:
        try:
            gate, operands = recipe(row)
        except (ValueError, KeyError, StopIteration) as error:
            raise ValueError(f"{row['syntax']}: {error}") from error
        index = recipes.setdefault(operands, len(recipes))
        rows.append((row['enum'], index, gate, len(operands)))
    print('/* Generated from the pinned LG200 assembly syntax. */')
    for operands, index in recipes.items():
        if operands:
            print(f'static const struct print_operand operands_{index}[] = {{')
            for field, kind, width, optional, label, (half, shift, bits) in operands:
                print(f'   {{{field}, {kind}, {width}, {optional}, "{label}", {int(half == "HI")}, {shift}, {bits}}},')
            print('};')
    print('static const struct print_row print_rows[LG200_OPCODE_COUNT] = {')
    for op, index, gate, count in rows:
        data = f'operands_{index}' if count else 'NULL'
        print(f'   [LG200_OPCODE_{op}] = {{{data}, {count}, {int(gate)}}},')
    print('};')


if __name__ == '__main__':
    main(sys.argv[1])
