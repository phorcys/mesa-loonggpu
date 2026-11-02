#version 450
/* A data-dependent loop with a per-lane condition break and a per-lane body
 * break.  The loop plan owns the loop's own condition terminator, so only the
 * body break is an early exit; once the loop plan started owning that
 * terminator this shape compiled, which is why it is no longer in REJECTED in
 * test_flag_matrix.py.  Compare two_breaks.frag, which has two body breaks. */
layout(location = 0) out vec4 color;
layout(location = 0) in vec2 uv;
void main() {
  float acc = 0.0;
  int n = int(uv.y * 16.0);
  for (int i = 0; i < n; ++i) {
    acc += uv.x * float(i);
    if (acc > 8.0) break;
  }
  color = vec4(acc);
}
