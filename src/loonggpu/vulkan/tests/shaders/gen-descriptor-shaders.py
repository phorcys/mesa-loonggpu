#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Regenerate the checked-in descriptor-array.h with glslangValidator."""
from pathlib import Path
import struct
import subprocess
import tempfile

root = Path(__file__).resolve().parent
lines = [
    '/* SPDX-License-Identifier: MIT */',
    '/* Generated from descriptor-array.{comp,vert,frag} with glslangValidator -V. */',
    '#include <stdint.h>',
]
with tempfile.TemporaryDirectory() as temp:
    for stage in ('comp', 'vert', 'frag'):
        output = Path(temp) / (stage + '.spv')
        subprocess.run(['glslangValidator', '-V',
                        str(root / ('descriptor-array.' + stage)),
                        '-o', str(output)], check=True)
        data = output.read_bytes()
        words = struct.unpack('<' + 'I' * (len(data) // 4), data)
        lines.append('static const uint32_t descriptor_' + stage + '[] = {')
        for i in range(0, len(words), 8):
            lines.append('   ' + ', '.join(hex(w) for w in words[i:i + 8]) + ',')
        lines.append('};')
(root / 'descriptor-array.h').write_text('\n'.join(lines) + '\n')
