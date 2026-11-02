#version 330 core
/* Sphere tracing of a sine-warped field: a 48-step dependent chain with a
 * three-evaluation normal at the end.  This is the fragment-shader case that
 * punishes any scheduling mistake that lengthens the loop-carried chain. */
uniform vec2 u_resolution;
in vec2 v_uv;
out vec4 o_color;

float field(vec3 p) {
  float t = 0.0;
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    p.xz = mat2(cos(fi * 0.7), -sin(fi * 0.7), sin(fi * 0.7), cos(fi * 0.7)) * p.xz;
    t += sin(p.x * 2.0 + fi) * cos(p.y * 2.0 - fi) * sin(p.z * 2.0 + fi * 0.5);
  }
  return length(p) - 0.85 + t * 0.12;
}

void main() {
  vec2 p = (v_uv * 2.0 - 1.0) * vec2(u_resolution.x / u_resolution.y, 1.0);
  vec3 ro = vec3(0.0, 0.0, -2.4);
  vec3 rd = normalize(vec3(p, 1.4));
  float t = 0.0;
  float hit = 0.0;
  for (int i = 0; i < 48; i++) {
    vec3 pos = ro + rd * t;
    float d = field(pos);
    if (d < 0.001) { hit = 1.0; break; }
    t += d * 0.85;
    if (t > 6.0) break;
  }
  vec3 color = vec3(0.02, 0.03, 0.06);
  if (hit > 0.5) {
    vec3 pos = ro + rd * t;
    float e = 0.002;
    vec3 n = normalize(vec3(field(pos + vec3(e, 0, 0)) - field(pos - vec3(e, 0, 0)),
                            field(pos + vec3(0, e, 0)) - field(pos - vec3(0, e, 0)),
                            field(pos + vec3(0, 0, e)) - field(pos - vec3(0, 0, e))));
    vec3 l = normalize(vec3(0.6, 0.8, -0.3));
    float diff = clamp(dot(n, l), 0.0, 1.0);
    float spec = pow(clamp(dot(reflect(-l, n), -rd), 0.0, 1.0), 48.0);
    color = vec3(0.35, 0.45, 0.6) * diff + vec3(1.0, 0.95, 0.85) * spec;
    color *= exp(-t * 0.18);
  }
  o_color = vec4(color / (color + vec3(1.0)), 1.0);
}
