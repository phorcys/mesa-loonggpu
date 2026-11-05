#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline ISA view checks, with no device or neighboring source tree."""
from pathlib import Path
import shutil
import csv
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

source = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='lg200-xml-pin-') as directory:
    root = Path(directory)
    for name in ('gen_lg200_xml.py', 'lg200.xml', 'gen_lg200_isa.py'):
        shutil.copyfile(source / name, root / name)
    shutil.copytree(source / 'pinned', root / 'pinned')
    xml = root / 'lg200.xml'
    original = xml.read_bytes()

    def run(args, success, diagnostic=None):
        before = xml.read_bytes()
        result = subprocess.run([sys.executable, str(root / 'gen_lg200_xml.py'), *args],
                                cwd=root, capture_output=True, text=True, timeout=15)
        assert (result.returncode == 0) == success, result.stderr
        if diagnostic:
            assert diagnostic in result.stderr, result.stderr
        if not success or '--write' not in args:
            assert xml.read_bytes() == before, 'failed/check invocation wrote the XML'

    run(['--check', '--strict'], True)
    for mode in ('--header', '--source'):
        result = subprocess.run([sys.executable, str(root / 'gen_lg200_isa.py'), mode, str(xml)],
                                capture_output=True, timeout=15)
        assert result.returncode == 0 and result.stdout, result.stderr

    # A stale projected field must be restored from the pin. Change the
    # canonical bytes directly so whitespace cannot account for the refusal.
    old = b'value-inst-hi="20080000"'
    assert original.count(old) == 1
    xml.write_bytes(original.replace(old, b'value-inst-hi="200c0000"'))
    run(['--check', '--strict'], False, 'stale')
    run(['--write', '--strict'], True)
    assert xml.read_bytes() == original

    # The seed and its printed example are local inputs. Change just the
    # scalar move destination (RD8) from s0 to s1.
    old = b'<seed inst-lo="00000066" inst-hi="0000001c" assembly="s_mov_b32 (scc) s0, zero"'
    new = b'<seed inst-lo="01000066" inst-hi="0000001c" assembly="s_mov_b32 (scc) s1, zero"'
    assert original.count(old) == 1
    changed = original.replace(old, new)
    xml.write_bytes(changed)
    run(['--write', '--strict'], True)
    assert xml.read_bytes() == changed
    run(['--check', '--strict'], True)
    xml.write_bytes(original)

    # Both seeds have unique decodes, but setting both reserved bits admits
    # two rows for the same buffer word. Reject this before emitting C.
    tree = ET.fromstring(original)
    for name, fixed, reserved, base, seed_hi in (
        ('load_v_buff_b32', 'bffc0000', '40000000', '29bc0000', '29bc040f'),
        ('store_v_buff_b128', 'f7fc0000', '08000000', '61bc0000', '61bc040f'),
    ):
        node = tree.find(f".//instruction[@name='{name}']")
        node.find('encoding').attrib.update({
            'fixed-mask-inst-hi': fixed, 'undefined-mask-inst-hi': reserved,
            'value-inst-hi': base,
        })
        node.find('seed').set('inst-hi', seed_hi)
    ambiguous = root / 'ambiguous.xml'
    ambiguous.write_bytes(ET.tostring(tree))
    result = subprocess.run([sys.executable, str(root / 'gen_lg200_isa.py'),
                             '--header', str(ambiguous)], capture_output=True, timeout=15)
    assert result.returncode != 0 and not result.stdout, 'generated an ambiguous buffer decoder'

    xml.write_bytes(original + b'\n')
    run(['--check', '--strict'], False, 'stale')
    run(['--write', '--strict'], True)
    assert xml.read_bytes() == original

    tree = ET.fromstring(original)
    inst = next(tree.iter('instruction'))
    fixed = int(inst.find('encoding').get('fixed-mask-inst-hi'), 16)
    assert fixed
    seed = inst.find('seed')
    word = int(seed.get('inst-hi'), 16) ^ (fixed & -fixed)
    seed.set('inst-hi', f'{word:08x}')
    xml.write_bytes(ET.tostring(tree))
    for flags in (['--check'], ['--check', '--strict'], ['--write'], ['--write', '--strict']):
        run(flags, False, 'seed does not match fixed fields')

    tree = ET.fromstring(original)
    inst = next(tree.iter('instruction'))
    inst.remove(inst.find('seed'))
    xml.write_bytes(ET.tostring(tree))
    run(['--write', '--strict'], False, 'no seed')
    xml.write_bytes(original)

    # A digest mismatch is detected before interpretation or any write.
    for name in ('lg200-encoding.tsv', 'LICENSE'):
        path = root / 'pinned' / name
        data = path.read_bytes()
        path.write_bytes(data + b'\n')
        run(['--write', '--strict'], False, 'pinned input digest mismatch')
        path.write_bytes(data)

    # A layout must never expose a print-ignored slot as a writable field.
    tsv = root / 'pinned/lg200-encoding.tsv'
    with tsv.open(newline='') as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        rows = list(reader)
    row = next(r for r in rows if r['mnemonic'] == 'atomic_v_buff_add_i64')
    row['operand_layout'] += ';VQ8@INST_LO[23:16]'
    candidate = root / 'candidate.tsv'
    with candidate.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=reader.fieldnames, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)
    run(['--tsv', str(candidate), '--write', '--strict'], False, 'differs from parameter mask')
print('PASS: isolated codec generation and stale, seed, digest and inactive-field checks')
