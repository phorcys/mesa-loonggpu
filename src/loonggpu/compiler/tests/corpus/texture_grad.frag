#version 450
// textureGrad-heavy fragment shader: four samples on one sampler, two distinct
// gradient pairs.  The descriptor and the size query are shared (one load each),
// and the LOD metric is computed once per gradient pair; what remains is the
// operand marshalling before each samp_d, which is what the group-copy fold in
// the post-RA pass removes.
layout(location = 0) in vec2 uv;
layout(location = 1) in vec2 du;
layout(location = 2) in vec2 dv;
layout(binding = 0) uniform sampler2D tex;
layout(location = 0) out vec4 colour;
void main() {
   vec4 a = textureGrad(tex, uv, du, dv);
   vec4 b = textureGrad(tex, uv * 0.5, du, dv);
   vec4 c = textureGrad(tex, uv + vec2(0.25), du * 2.0, dv * 2.0);
   vec4 d = textureGrad(tex, uv * 0.25, du, dv);
   colour = a + b + c + d;
}
