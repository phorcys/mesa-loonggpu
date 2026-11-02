#version 330 core
/* Screen-space ambient occlusion: 32 hemisphere samples against the depth
 * texture, normal reconstructed from the depth gradient.  Depth sampling plus a
 * long unrolled loop is the shape that made the driver's texture-coordinate
 * lowering and the scheduler interesting. */
uniform sampler2D t_depth;
uniform sampler2D t3;
uniform vec2 u_resolution;
in vec2 v_uv;
out vec4 o_color;

vec3 reconstruct(vec2 uv) {
  float d = texture(t_depth, uv).r;
  return vec3(uv * 2.0 - 1.0, d);
}

void main() {
  vec3 p = reconstruct(v_uv);
  vec3 dx = reconstruct(v_uv + vec2(1.0 / u_resolution.x, 0.0)) - p;
  vec3 dy = reconstruct(v_uv + vec2(0.0, 1.0 / u_resolution.y)) - p;
  vec3 n = normalize(cross(dx, dy) + vec3(0.0, 0.0, 1e-5));
  vec3 rnd = texture(t3, v_uv * 8.0).xyz * 2.0 - 1.0;
  vec3 t = normalize(rnd - n * dot(rnd, n));
  vec3 b = cross(n, t);
  float occ = 0.0;
  float radius = 0.06;
  for (int i = 0; i < 32; i++) {
    float fi = float(i);
    float ang = fi * 2.39996323;
    float rad = sqrt((fi + 0.5) / 32.0);
    vec3 dir = t * (cos(ang) * rad) + b * (sin(ang) * rad) + n * (0.6 + 0.4 * rad);
    vec3 s = p + dir * radius;
    vec2 suv = s.xy * 0.5 + 0.5;
    float sd = reconstruct(suv).z;
    float dz = s.z - sd;
    occ += (dz > 0.002 && dz < radius * 4.0) ? 1.0 : 0.0;
  }
  float ao = 1.0 - occ / 32.0 * 0.9;
  o_color = vec4(vec3(ao), 1.0);
}
