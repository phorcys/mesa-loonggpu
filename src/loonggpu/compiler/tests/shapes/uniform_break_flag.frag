#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

/* The flag form of uniform_break.frag. */
void main() {
  vec2 u = uv;
  vec4 acc = vec4(u, 1.0, 0.0);
  int n = int(u.y * 12.0) + 1;
  bool stop = false;
  for (int i = 0; i < n; ++i) {
    if (!stop) {
      if (i == 2)
        stop = true;
      else {
        acc += vec4(0.25);
        acc *= 0.75;
      }
    }
  }
  color = acc;
}
