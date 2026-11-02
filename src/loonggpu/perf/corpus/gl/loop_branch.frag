#version 330 core
/* Divergent control flow: a data-dependent loop with two exits and a nested
 * inner loop.  Exercises the mask stack and the loop rewrite, which is where
 * divergent execution bugs show up as wrong pixels rather than as crashes. */
uniform sampler2D t0;
in vec2 v_uv;
out vec4 o_color;

void main() {
  float x = texture(t0, v_uv).r;
  float acc = 0.0;
  int i = 0;
  while (i < 32) {
    if (x > 0.75 && i > 4) break;
    if (x < 0.15) { acc += 0.25; i += 2; continue; }
    for (int j = 0; j < 4; j++) {
      acc += sin(float(i + j) * 0.3 + x) * 0.5;
      if (acc > 6.0) { acc = 6.0; }
    }
    acc += cos(x * 10.0 + float(i)) * 0.25;
    i++;
  }
  float y = fract(acc * 0.1);
  o_color = vec4(y, fract(acc * 0.37), fract(acc), 1.0);
}
