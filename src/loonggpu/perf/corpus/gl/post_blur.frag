#version 330 core
/* Two-pass separable gaussian plus tonemap: 15 taps in each direction, run in
 * one pass here so the measurement is self-contained.  Bandwidth-shaped, so it
 * is the case most sensitive to address arithmetic and load scheduling. */
uniform sampler2D t0;
uniform vec2 u_resolution;
in vec2 v_uv;
out vec4 o_color;

vec3 blur(vec2 dir) {
  vec2 texel = dir / u_resolution;
  float w[8] = float[8](0.22702703, 0.19459459, 0.12162162, 0.05405405,
                        0.01621622, 0.00810811, 0.00202703, 0.00040541);
  vec3 sum = texture(t0, v_uv).rgb * w[0];
  for (int i = 1; i < 8; i++) {
    sum += texture(t0, v_uv + texel * float(i)).rgb * w[i];
    sum += texture(t0, v_uv - texel * float(i)).rgb * w[i];
  }
  return sum;
}

void main() {
  vec3 h = blur(vec2(1.0, 0.0));
  vec3 v = blur(vec2(0.0, 1.0));
  vec3 c = mix(h, v, 0.5) * 1.6 + 0.02;
  c = c / (c + vec3(1.0));
  c = pow(c, vec3(1.0 / 2.2));
  float dither = fract(sin(dot(v_uv * u_resolution, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
  o_color = vec4(c + dither / 255.0, 1.0);
}
