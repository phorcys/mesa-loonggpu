#version 330 core
/* Transcendental throughput: 64 iterations of sin/cos/exp/log/pow/inversesqrt
 * on a loop-carried value.  The counts of these instructions are exactly what
 * the compiler's constant folding and legalisation decide, so this case shows
 * a code-size change as a time change. */
in vec2 v_uv;
out vec4 o_color;

void main() {
  vec3 p = vec3(v_uv, 0.5 + v_uv.x * v_uv.y);
  for (int i = 0; i < 64; i++) {
    float fi = float(i);
    p = vec3(sin(p.x * 1.3 + fi * 0.1) + cos(p.y * 0.7 - fi * 0.05),
             exp(-abs(p.y) * 0.6) + log(1.0 + abs(p.z) + fi * 0.01),
             pow(abs(p.x) + 0.5, 0.75) + inversesqrt(abs(p.z) + 1.0));
    p = p / (1.0 + length(p) * 0.15);
  }
  vec3 c = fract(p * 3.0);
  o_color = vec4(c, 1.0);
}
