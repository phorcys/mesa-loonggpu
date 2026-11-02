#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

/* A per-lane break inside the loop body, with work after it.  A lane whose uv.x
 * is above the threshold stops looping and keeps acc; the others halve it every
 * iteration.  per_lane_break_flag.frag computes the same thing with a stop
 * flag, so the two images must be identical.  They are not (2026-10-21): see
 * glsl_runner.c and WORKLOG round 337. */
void main() {
  vec2 u = uv;
  vec4 acc = vec4(u, 1.0, 0.0);
  int n = int(u.y * 12.0) + 1;
  for (int i = 0; i < n; ++i) {
    if (u.x > 0.5)
      break;
    acc *= 0.5;
  }
  color = acc;
}
