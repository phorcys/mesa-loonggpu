#version 450
/* Two per-lane breaks in one data-dependent loop, both with code after them:
 * the loop plan owns the header test, each break is a diamond whose merge is
 * the loop's exit, and the exit's phis are copied at two different break
 * points.  The corpus had no shape with more than one break, so nothing pinned
 * the multi-break masked exit or the per-break phi materialization under the
 * codegen switches and the exec-mask emission cross-checks. */
layout(location = 0) out vec4 color;
layout(location = 0) in vec2 uv;

void main() {
  vec4 acc = vec4(uv, 1.0, 0.0);
  int n = int(uv.y * 12.0) + 1;
  for (int i = 0; i < n; ++i) {
    if (acc.x * float(i) > 2.0)
      break;
    acc += vec4(float(i) * 0.5);
    if (acc.y > 3.0 && uv.x > 0.25)
      break;
    acc *= 0.75;
  }
  color = acc;
}
