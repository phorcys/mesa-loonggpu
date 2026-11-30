#version 450
layout(location = 0) in vec4 in_pos_uv;
layout(location = 0) out vec2 uv;
void main() { uv = in_pos_uv.zw; gl_Position = vec4(in_pos_uv.xy, 0.0, 1.0); }
