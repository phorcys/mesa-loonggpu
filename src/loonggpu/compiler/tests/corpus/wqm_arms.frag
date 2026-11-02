#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

/* Whole-quad mode (helper lanes) with a divergent region on top: the derivative
 * forces the s_wqm entry pair, and the branch puts a region mask inside the
 * widened body.  The point of the case is the A/B: the old selector emission and
 * the per-instruction PJ2 emission must produce the same image, because both
 * describe the same mask values (entry pair, region, restore).  The control
 * flow is uniform per lane column, so a lane that takes the cheap arm still has
 * to see the widened mask restored before the export. */
void main() {
  vec2 u = uv;
  float w = (u.y > 0.5) ? fwidth(u.x) : 0.25;
  vec3 c = vec3(u, w);
  if (u.x > 0.5)
    c *= 0.5;
  color = vec4(c, 1.0);
}
