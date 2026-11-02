#version 330 core
/* Terrain splatting with four material textures, a fog term and a water band:
 * texture-unit pressure plus long dependent chains of mix()/smoothstep(). */
uniform sampler2D t0;
uniform sampler2D t1;
uniform sampler2D t2;
uniform sampler2D t3;
in vec2 v_uv;
out vec4 o_color;

float height(vec2 p) {
  float h = 0.0;
  float amp = 0.5;
  vec2 q = p;
  for (int i = 0; i < 4; i++) {
    h += texture(t0, q).r * amp;
    q = q * 2.03 + vec2(0.31, 0.17);
    amp *= 0.5;
  }
  return h;
}

void main() {
  vec2 uv = v_uv * 4.0;
  float h = height(uv);
  float slope = clamp(abs(dFdx(h)) + abs(dFdy(h)), 0.0, 1.0);
  vec3 grass = texture(t1, uv * 1.5).rgb;
  vec3 rock = texture(t2, uv * 1.5).rgb;
  vec3 snow = vec3(texture(t3, uv * 0.75).rgb) * 1.1;
  vec3 albedo = mix(grass, rock, smoothstep(0.05, 0.35, slope));
  albedo = mix(albedo, snow, smoothstep(0.62, 0.80, h));
  float water = 1.0 - smoothstep(0.30, 0.34, h);
  albedo = mix(albedo, vec3(0.08, 0.14, 0.19) + 0.05 * sin(uv.x * 30.0), water * 0.85);
  float sun = clamp(dot(normalize(vec3(-0.4, 0.7, 0.6)), normalize(vec3(slope, 1.0, 0.2))), 0.0, 1.0);
  vec3 c = albedo * (0.25 + 0.85 * sun);
  float fog = 1.0 - exp(-length(uv) * 0.35);
  c = mix(c, vec3(0.6, 0.65, 0.72), fog * 0.5);
  o_color = vec4(c, 1.0);
}
