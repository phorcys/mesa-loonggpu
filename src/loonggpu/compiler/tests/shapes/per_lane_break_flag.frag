#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

/* The flag form of per_lane_break.frag: identical semantics with no break
 * statement, so the two images must match. */
void main() {
  vec2 u = uv;
  vec4 acc = vec4(u, 1.0, 0.0);
  int n = int(u.y * 12.0) + 1;
  bool stop = false;
  for (int i = 0; i < n; ++i) {
    if (!stop) {
      if (u.x > 0.5)
        stop = true;
      else
        acc *= 0.5;
    }
  }
  color = acc;
}
