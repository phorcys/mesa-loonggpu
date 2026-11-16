#version 450
/* Robust image access has to clamp the integer texel address and gather
 * coordinates in this shader. */
layout(location = 0) in vec2 uv;
layout(binding = 0) uniform sampler2D tex;
layout(location = 0) out vec4 colour;
void main() {
   vec4 texel = texelFetch(tex, ivec2(uv * 64.0), 0);
   vec4 gathered = textureGather(tex, uv, 1);
   colour = texel + gathered;
}
