#version 330 core
/* Vertex displacement through six octaves of value noise and an analytic
 * normal from two extra noise evaluations: a long dependent chain per vertex,
 * so it measures the vertex shader's scheduling and code size. */
uniform vec2 u_grid;
uniform sampler2D t0;
out vec2 v_uv;
out vec3 v_normal;

float noise(vec2 p) {
  return texture(t0, p * 0.25).r * 2.0 - 1.0;
}

float fbm(vec2 p) {
  float h = 0.0, amp = 0.5;
  for (int i = 0; i < 6; i++) {
    h += noise(p) * amp;
    p = p * 2.07 + vec2(0.31, 0.13);
    amp *= 0.5;
  }
  return h;
}

void main() {
  int id = gl_VertexID;
  int cell = id / 6;
  int corner = id - cell * 6;
  vec2 g = u_grid;
  int gx = int(g.x);
  vec2 c = vec2(float(cell - (cell / gx) * gx), float(cell / gx));
  vec2 off = vec2(float(corner == 1 || corner == 3 || corner == 5),
                  float(corner >= 2 && corner != 4));
  vec2 uv = (c + off) / g;
  float e = 1.0 / 64.0;
  float h = fbm(uv);
  float hx = fbm(uv + vec2(e, 0.0));
  float hy = fbm(uv + vec2(0.0, e));
  vec3 n = normalize(vec3((h - hx) / e, (h - hy) / e, 1.0));
  v_uv = uv;
  v_normal = n;
  gl_Position = vec4((uv * 2.0 - 1.0) + n.xy * 0.05, h * 0.05, 1.0);
}
