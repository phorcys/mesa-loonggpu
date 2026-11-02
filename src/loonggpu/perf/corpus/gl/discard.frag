#version 330 core
/* Alpha-tested foliage: four texture reads, discard on a threshold and a
 * derivative-based normal.  Discard is the mask-stack case: the shader must
 * keep the surviving lanes' values alive across the branch. */
uniform sampler2D t0;
uniform sampler2D t1;
uniform sampler2D t2;
uniform sampler2D t3;
in vec2 v_uv;
out vec4 o_color;

void main() {
  vec2 uv = v_uv * 6.0;
  vec4 c0 = texture(t0, uv);
  vec4 c1 = texture(t1, uv * 1.7 + 0.13);
  vec4 c2 = texture(t2, uv * 0.7 - 0.21);
  float alpha = c0.a * 0.5 + c1.a * 0.3 + c2.a * 0.2;
  /* The driver rejects derivatives after a terminate ("derivatives after
   * terminate require separate exact and helper masks"), so the gradient comes
   * before the alpha test.  Keep the order; it is a real limitation of the
   * mask machinery, recorded in WORKLOG. */
  vec2 grad = vec2(dFdx(alpha), dFdy(alpha));
  if (alpha < 0.45) discard;
  vec3 n = normalize(vec3(grad, 0.5));
  vec3 l = normalize(vec3(0.4, 0.6, 0.8));
  float diff = clamp(dot(n, l), 0.0, 1.0);
  vec3 tex = c0.rgb * c1.rgb + c2.rgb;
  vec3 spec = vec3(pow(diff, 32.0));
  o_color = vec4(tex * (0.3 + 0.7 * diff) + spec * 0.4, 1.0);
}
