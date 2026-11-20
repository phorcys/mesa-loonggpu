#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile actual Mesa/KMD encoders and compare the admitted linear subset.

No device is opened. KMD source path is explicit; no copied expected encoder.
"""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('kernel', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=True)
common = Path(__file__).resolve().parents[1]
kernel = a.kernel.resolve() / 'gpu'
stubs = out / 'include/linux'
stubs.mkdir(parents=True, exist_ok=True)
(stubs/'types.h').write_text('#include <stdint.h>\n#include <stdbool.h>\ntypedef uint32_t u32; typedef uint64_t u64;\n')
(stubs/'errno.h').write_text('#define EINVAL 22\n#define ENOSPC 28\n')
(stubs/'string.h').write_text('#include <string.h>\n')
cmd = ['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIC', '-shared',
       '-I'+str(stubs.parent), '-I'+str(kernel.parent/'include'), str(kernel/'loonggpu_xdma.c'),
       str(common/'loonggpu_xdma.c'), '-o', str(out/'encoders.so')]
r = subprocess.run(cmd, capture_output=True, text=True)
(out/'build.log').write_text(r.stdout+r.stderr)
r.check_returncode()
lib = C.CDLL(str(out/'encoders.so'))
u32, u64 = C.c_uint32, C.c_uint64
ptr = C.POINTER(u32)
lib.loonggpu_xdma_linear_size.argtypes = [u64,u64,u64,C.c_bool]
lib.loonggpu_xdma_linear_size.restype = u32
lib.loonggpu_xdma_linear_pack.argtypes = [ptr,u32,u64,u64,u64,u32,C.c_bool]
lib.loonggpu_xdma_linear_pack.restype = C.c_bool
lib.loonggpu_xdma_encode_copy.argtypes = [ptr,u32,u64,u64,u32]
lib.loonggpu_xdma_encode_fill.argtypes = [ptr,u32,u64,u32,u32]
lib.loonggpu_xdma_grid_pack.argtypes = [ptr,u32,u64,u64,u32,u32,u32,u32]
lib.loonggpu_xdma_grid_pack.restype = C.c_bool
lib.loonggpu_xdma_grid_size.argtypes = [u32,u32,u32,u32]
lib.loonggpu_xdma_grid_size.restype = u32
capacity = 262160
buf, ref = (u32*capacity)(), (u32*capacity)()
cases = 0
copy4_admitted = 0
# Copy prefers 8-byte elements and falls back to 4-byte elements when the
# addresses or the length are only 4-byte aligned; fill always uses 4 bytes.
for fill, step in [(False, 8), (False, 4), (True, 4)]:
    sizes = [0,1,4,8,12,16,4096,65534*step,65535*step,65536*step,
             65537*step,131070*step,131071*step,0xfffffff8,0xfffffffc,0xffffffff]
    for size in sizes:
        for src,dst in [(0x1200000100,0x3400000200),(0x100000,0x100000),
                        (0x100000,0x100008),(1<<40,0x200000),
                        (0x100000,(1<<40)-16),(0x100004,0x200004),
                        (0x100000,0xfffffffffffffff8)]:
            C.memset(buf,0x6d,C.sizeof(buf)); C.memset(ref,0x6d,C.sizeof(ref))
            dw = lib.loonggpu_xdma_linear_size(src,dst,size,fill)
            used = (lib.loonggpu_xdma_encode_fill(ref,capacity,dst,size,0x91e247ac) if fill else
                    lib.loonggpu_xdma_encode_copy(ref,capacity,src,dst,size))
            ok = lib.loonggpu_xdma_linear_pack(buf,capacity,src,dst,size,0x91e247ac,fill)
            assert ok == (used > 0) == (dw > 0)
            assert bytes(buf) == bytes(ref)
            if dw:
                # The encoder picks the element size from alignment, not from
                # the loop that generated the case.
                if fill:
                    elem = 4
                elif not ((src | dst | size) & 7):
                    elem = 8
                else:
                    elem = 4
                assert dw == used
                consumed = 0
                for j in range(0,dw,16):
                    width = buf[j+2] & 65535
                    assert 0 < width <= 65535 and buf[j+2] >> 16 == 1
                    assert buf[j] == 0x800001
                    assert buf[j+1] == (0x700 if fill else (0x101 if elem == 8 else 0x100))
                    assert (buf[j+6]<<32 | buf[j+5]) == dst+consumed
                    assert (buf[j+4]<<32 | buf[j+3]) == (0x91e247ac if fill else src+consumed)
                    assert buf[j+7] == (0 if fill else width*elem) and buf[j+8] == width*elem
                    assert buf[j+9] == 3 and not any(buf[j+10:j+16])
                    consumed += width*elem
                assert consumed == size
                if not fill:
                    # The unified grid encoder must reproduce the linear (and
                    # therefore the kernel) packets for a single row: one
                    # encoder, one output.
                    C.memset(buf,0x6d,C.sizeof(buf))
                    assert lib.loonggpu_xdma_grid_pack(buf,capacity,src,dst,
                                                       size,1,size,size)
                    assert bytes(buf) == bytes(ref)
                if not fill and elem == 4:
                    copy4_admitted += 1
                C.memset(buf,0x6d,C.sizeof(buf))
                assert not lib.loonggpu_xdma_linear_pack(buf,dw-1,src,dst,size,0,fill)
                assert all(x == 0x6d6d6d6d for x in buf)
            cases += 1
# The 4-byte-aligned copy subset must actually be admitted, not merely agree.
assert copy4_admitted > 0, 'no 4-byte copy case was encodable'
# A strided grid names the row pitch, its line count and both line addresses;
# the same shape in two rows is one packet, and a too-small buffer is refused
# without touching the caller's memory.
grid = (u32*32)()
assert lib.loonggpu_xdma_grid_pack(grid,32,0x100000,0x200000,64,2,128,128)
assert grid[0] == 0x800001 and grid[2] == (2<<16 | 8)
assert grid[7] == 128 and grid[8] == 128 and grid[9] == 3
assert lib.loonggpu_xdma_grid_size(64,2,128,128) == 16
C.memset(grid,0x6d,C.sizeof(grid))
assert not lib.loonggpu_xdma_grid_pack(grid,15,0x100000,0x200000,64,2,128,128)
assert all(x == 0x6d6d6d6d for x in grid)
# A shape whose pitches are smaller than a row is not expressible.
assert not lib.loonggpu_xdma_grid_pack(grid,32,0x100000,0x200000,64,2,32,128)
assert lib.loonggpu_xdma_grid_size(64,2,32,128) == 0
assert not lib.loonggpu_xdma_linear_size(0x100000,0x200000,1<<32,False)
assert not lib.loonggpu_xdma_linear_pack(None,capacity,0x100000,0x200000,16,0,False)
files = [kernel/'loonggpu_xdma.c',kernel/'loonggpu_xdma.h',common/'loonggpu_xdma.c',common/'loonggpu_xdma.h']
(out/'result.json').write_text(json.dumps({'cases':cases,'command':cmd,'hardware':False,
    'sha256':{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},indent=2)+'\n')
print(f'PASS {cases} actual KMD/Mesa encodings, complete output, row boundaries, rejection canaries')
