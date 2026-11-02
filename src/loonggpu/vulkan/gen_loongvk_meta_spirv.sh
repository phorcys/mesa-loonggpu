#!/bin/sh
#
# Copyright 2026 LoongGPU contributors
# SPDX-License-Identifier: MIT
#
# Regenerate src/loonggpu/vulkan/loongvk_meta_spirv.h from the GLSL sources
# below.  Run from the Mesa root.
set -eu
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat > "$tmp/resolve.vert" <<'EOF'
#version 450
layout(location = 0) out vec2 v_uv;
void main() {
   vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
   v_uv = p;
   gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
EOF
cat > "$tmp/resolve.frag" <<'EOF'
#version 450
layout(set = 0, binding = 0) uniform sampler2DMS ms;
layout(push_constant) uniform Push { ivec2 src_offset; } pc;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 color;
void main() {
   ivec2 base = ivec2(v_uv * vec2(textureSize(ms)));
   ivec2 ij = base + pc.src_offset;
   vec4 s = texelFetch(ms, ij, 0) + texelFetch(ms, ij, 1) +
            texelFetch(ms, ij, 2) + texelFetch(ms, ij, 3);
   color = s * 0.25;
}
EOF
cat > "$tmp/blit.frag" <<'EOF'
#version 450
layout(set = 0, binding = 0) uniform sampler2D src;
layout(push_constant) uniform Push { vec2 scale; vec2 offset; } pc;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 color;
void main() {
   color = texture(src, v_uv * pc.scale + pc.offset);
}
EOF
cat > "$tmp/blit3d.frag" <<'EOF'
#version 450
layout(set = 0, binding = 0) uniform sampler2DArray src;
layout(push_constant) uniform Push { vec2 scale; vec2 offset; float layer; } pc;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 color;
void main() {
   color = texture(src, vec3(v_uv * pc.scale + pc.offset, pc.layer));
}
EOF
for f in resolve.vert resolve.frag blit.frag blit3d.frag; do
   glslangValidator -V "$tmp/$f" -o "$tmp/$f.spv" > /dev/null
done
python3 - "$tmp" <<'PY'
import struct, sys
tmp = sys.argv[1]
out = ['/* Generated from GLSL with glslangValidator -V (regenerate with',
       ' * src/loonggpu/vulkan/gen_loongvk_meta_spirv.sh); embedded SPIR-V for the',
       ' * resolve/blit pipelines, which need a real VkShaderModule because the',
       ' * meta sampled-view path cannot fetch multisample texels. */',
       '#ifndef LOONGVK_META_SPIRV_H', '#define LOONGVK_META_SPIRV_H', '',
       '#include <stdint.h>', '']
for name, fn in (('loongvk_meta_resolve_vs_spv', 'resolve.vert.spv'),
                 ('loongvk_meta_resolve_fs_spv', 'resolve.frag.spv'),
                 ('loongvk_meta_blit_fs_spv', 'blit.frag.spv'),
                 ('loongvk_meta_blit3d_fs_spv', 'blit3d.frag.spv')):
    data = open(tmp + '/' + fn, 'rb').read()
    words = struct.unpack('<%dI' % (len(data) // 4), data)
    out.append('static const uint32_t %s[] = {' % name)
    line = '   '
    for w in words:
        line += ' 0x%08x,' % w
        if len(line) > 76:
            out.append(line); line = '   '
    if line.strip():
        out.append(line)
    out.append('};'); out.append('')
out.append('#endif /* LOONGVK_META_SPIRV_H */')
open('src/loonggpu/vulkan/loongvk_meta_spirv.h', 'w').write('\n'.join(out) + '\n')
PY
echo "wrote src/loonggpu/vulkan/loongvk_meta_spirv.h"
