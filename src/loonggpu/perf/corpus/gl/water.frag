#version 330 core
/* Water surface: two normal maps, fresnel, refraction offset and a specular
 * lobe.  The dependent texture chain (normal -> refraction uv -> fetch) is the
 * part a scheduler can get wrong. */
uniform sampler2D t0;
uniform sampler2D t1;
uniform sampler2D t3;
in vec2 v_uv;
out vec4 o_color;

void main() {
  vec2 uv = v_uv;
  vec3 n1 = texture(t1, uv * 3.0).xyz * 2.0 - 1.0;
  vec3 n2 = texture(t1, uv * 7.0 + vec2(0.37, 0.11)).xyz * 2.0 - 1.0;
  vec3 n = normalize(vec3(n1.xy * 0.6 + n2.xy * 0.4, 1.0));
  vec3 v = normalize(vec3(uv * 2.0 - 1.0, 1.0));
  float fres = 0.02 + 0.98 * pow(1.0 - max(dot(n, v), 0.0), 5.0);
  vec2 refr = uv + n.xy * 0.035;
  vec3 under = texture(t0, refr).rgb;
  vec3 refl = texture(t3, vec2(uv.x * 0.5 + 0.25, 1.0 - uv.y)).rgb;
  vec3 h = normalize(normalize(vec3(0.3, 0.6, 0.7)) + v);
  float spec = pow(max(dot(n, h), 0.0), 220.0) * 3.0;
  vec3 c = mix(under * vec3(0.55, 0.75, 0.85), refl, fres) + spec;
  float foam = smoothstep(0.72, 0.78, n2.x * 0.5 + n2.y * 0.5);
  c = mix(c, vec3(0.95), foam * 0.35);
  o_color = vec4(c / (c + vec3(1.0)), 1.0);
}
