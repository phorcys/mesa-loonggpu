#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

/* A wave-uniform break (the stop index does not depend on the lane), with work
 * after it.  uniform_break_flag.frag is the flag form; the two images must
 * match, which makes this pair the control for per_lane_break.frag. */
void main() {
  vec2 u = uv;
  vec4 acc = vec4(u, 1.0, 0.0);
  int n = int(u.y * 12.0) + 1;
  for (int i = 0; i < n; ++i) {
    if (i == 2)
      break;
    acc += vec4(0.25);
    acc *= 0.75;
  }
  color = acc;
}
