#version 330 core
/* Game-shaped forward PBR: eight punctual lights, GGX + Smith + Schlick, three
 * material textures and a cheap analytic environment.  This is the standard
 * "expensive fragment shader" case: long live ranges across the light loop and
 * a lot of transcendentals per pixel. */
uniform sampler2D t0;
uniform sampler2D t1;
uniform sampler2D t2;
uniform vec4 u_params;
in vec2 v_uv;
out vec4 o_color;

vec3 environment(vec3 n, vec3 v, vec3 albedo, float rough, float metal) {
  float up = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 sky = mix(vec3(0.10, 0.13, 0.20), vec3(0.55, 0.65, 0.85), up);
  vec3 ground = vec3(0.16, 0.13, 0.10);
  vec3 c = mix(ground, sky, up);
  vec3 r = reflect(-v, n);
  float f = pow(1.0 - max(dot(n, v), 0.0), 5.0);
  vec3 f0 = mix(vec3(0.04), albedo, metal);
  return mix(c * albedo, mix(ground, sky, r.y * 0.5 + 0.5), f + metal * 0.5) * (1.0 - rough * 0.6);
}

void main() {
  vec3 n = normalize(texture(t1, v_uv).xyz * 2.0 - 1.0);
  vec3 albedo = texture(t0, v_uv).rgb;
  vec2 rm = texture(t2, v_uv).xy;
  float rough = clamp(rm.x, 0.04, 1.0);
  float metal = rm.y;
  vec3 v = normalize(vec3(v_uv * 2.0 - 1.0, 1.0));
  vec3 color = environment(n, v, albedo, rough, metal) * 0.25;
  vec3 pos = vec3(v_uv * 2.0 - 1.0, 0.0);
  for (int i = 0; i < 8; i++) {
    float fi = float(i);
    vec3 lp = vec3(sin(fi * 1.7) * 0.8, cos(fi * 2.3) * 0.8, 1.2 + fi * 0.12);
    vec3 l = normalize(lp - pos);
    vec3 h = normalize(l + v);
    float ndl = max(dot(n, l), 0.0);
    float ndh = max(dot(n, h), 0.0);
    float ndv = max(dot(n, v), 1e-4);
    float a = rough * rough;
    float aa = a * a;
    float denom = ndh * ndh * (aa - 1.0) + 1.0;
    float d = aa / (3.14159265 * denom * denom);
    float k = a * 0.5;
    float g = (ndl / (ndl * (1.0 - k) + k)) * (ndv / (ndv * (1.0 - k) + k));
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    vec3 f = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
    color += d * g * f * ndl * vec3(1.0, 0.95, 0.9) * (2.0 + fi * 0.25);
  }
  o_color = vec4(color / (color + vec3(1.0)), 1.0);
}
