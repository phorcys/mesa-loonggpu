#version 330 core
/* Four render targets, each filled with a different function of the same
 * inputs: MRT is a register-pressure and store-scheduling shape the corpus did
 * not have. */
uniform sampler2D t0;
uniform sampler2D t1;
in vec2 v_uv;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;

void main() {
  vec3 a = texture(t0, v_uv).rgb;
  vec3 n = texture(t1, v_uv * 2.0).rgb * 2.0 - 1.0;
  float d = clamp(dot(normalize(n), normalize(vec3(v_uv * 2.0 - 1.0, 1.0))), 0.0, 1.0);
  o0 = vec4(a * (0.2 + 0.8 * d), 1.0);
  o1 = vec4(n * 0.5 + 0.5, 1.0);
  o2 = vec4(vec3(d) * (a + 0.5), 1.0);
  o3 = vec4(fract(a + d), 1.0);
}
