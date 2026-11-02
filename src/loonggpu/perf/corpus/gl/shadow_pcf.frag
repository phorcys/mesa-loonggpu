#version 330 core
/* Shadow lookup with a 32-tap rotated Poisson PCF and a slope-scaled bias: the
 * kind of shader a forward renderer runs once per light per pixel. */
uniform sampler2D t0;
uniform sampler2D t3;
uniform vec2 u_resolution;
in vec2 v_uv;
out vec4 o_color;

float shadow(vec2 uv, float ref, float bias) {
  vec2 rot = texture(t3, uv * 6.0).xy * 2.0 - 1.0;
  float s = sin(rot.x * 3.14159), c = cos(rot.y * 3.14159);
  mat2 r = mat2(c, -s, s, c);
  float sum = 0.0;
  float texel = 1.0 / 2048.0;
  for (int i = 0; i < 32; i++) {
    float fi = float(i);
    float ang = fi * 2.39996323;
    float rad = sqrt((fi + 0.5) / 32.0) * 4.0;
    vec2 o = r * vec2(cos(ang), sin(ang)) * rad * texel;
    float d = texture(t0, uv + o).r;
    sum += (ref - bias > d) ? 0.0 : 1.0;
  }
  return sum / 32.0;
}

void main() {
  vec2 uv = v_uv * 0.5 + 0.5;
  float ref = texture(t0, uv).r;
  float bias = max(0.0025 * (1.0 - ref), 0.0004) + 0.0002 * sin(uv.x * 40.0);
  float s = shadow(uv, ref, bias);
  vec3 base = texture(t3, uv * 3.0).rgb;
  o_color = vec4(base * (0.15 + 0.85 * s), 1.0);
}
