# SPDX-License-Identifier: MIT
"""Exercise the two bound positions and the disabled lanes of a guarded break."""
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

SHADER = """#version 450
layout(local_size_x=8, local_size_y=8) in;
layout(std430,binding=0) buffer Out { uint words[]; };
void main() {
   uint id = gl_LocalInvocationIndex;
   uint bits = ((id & 1u) << 31) | ((id & 2u) != 0u ? 0x7f800000u : 0u)
               | ((id & 4u) != 0u ? 0x00400000u : 0u);
   uint base = BASE;
   uint acc = 0u;
   for (uint i=0u; i<3u+(id & 3u); ++i) {
      uint v = base ^ ((0u - (i & 1u)) & FLIP);
      acc = 5u*acc + v + 1u;
      if ((COMPARE) && (GUARD)) break;
      acc += 7u;
   }
   words[id+64u] = acc;
}
"""


def check_guarded_breaks(binary):
    modes = [
        ("int(v)", "1", 1, lambda v: v if v < 2**31 else v - 2**32),
        ("v", "1u", 1, int),
        ("uintBitsToFloat(v)", "0.5", 0.5, lambda v: struct.unpack("<f", struct.pack("<I", v))[0]),
    ]
    env = os.environ | {"LCO_SSBO_SLOTS": "1", "LCO_RA_VERIFY": "values"}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "guarded_break.comp"
        for value, literal, limit, convert in modes:
            for left in (False, True):
                compare = f"{literal} < {value}" if left else f"{value} < {literal}"
                for invariant in (True, False):
                    guard = "(id & 8u) == 0u" if invariant else "((id ^ i) & 1u) == 0u"
                    floating = value.startswith("uintBits")
                    # The offline evaluator supports ordered FP32 comparisons of
                    # zero, normal values, infinities and NaNs.
                    base = "((id & 2u) == 0u && (id & 4u) != 0u ? bits | 0x3f800000u : bits)" if floating else "bits"
                    flip = 0x80000000 if floating else 0xffffffff
                    path.write_text(SHADER.replace("COMPARE", compare).replace("GUARD", guard)
                                    .replace("BASE", base).replace("FLIP", f"{flip}u"))
                    result = subprocess.run([binary, "--replay-compute-wave", path], env=env,
                                            capture_output=True, text=True, timeout=60)
                    if result.returncode:
                        raise ValueError(f"{compare}, {guard}: {result.stderr.strip()}")
                    for first, row in zip((0, 32), result.stdout.splitlines(), strict=True):
                        image = [37*i % 213 for i in range(64)] + [0xa5a5a5a5] * 64
                        for lane in range(first, first+32):
                            bits = ((lane & 1) << 31) | (0x7f800000 if lane & 2 else 0) | (0x00400000 if lane & 4 else 0)
                            if floating and not (lane & 2) and lane & 4:
                                bits |= 0x3f800000
                            acc = 0
                            for i in range(3+(lane & 3)):
                                v = bits ^ (flip if i & 1 else 0)
                                acc = (5*acc + v + 1) & 0xffffffff
                                enabled = not (lane & 8) if invariant else not ((lane ^ i) & 1)
                                if enabled and (limit < convert(v) if left else convert(v) < limit):
                                    break
                                acc = (acc + 7) & 0xffffffff
                            image[64+lane] = acc
                        number, *words = row.split()
                        if int(number) != first or [int(v, 16) for v in words] != image:
                            raise ValueError(f"{compare}, {guard}, wave {first}: incorrect SSBO")
