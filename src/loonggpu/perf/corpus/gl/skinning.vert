#version 330 core
/* Vertex skinning with a 64-bone palette built from sines (no uniform array, so
 * the case is self-contained) and four weighted influences per vertex, plus
 * normal transformation.  This is the vertex-side register-pressure case. */
uniform vec2 u_grid;
out vec2 v_uv;
out vec3 v_normal;

mat3 bone_rot(int b) {
  float a = float(b) * 0.0981 + 0.3;
  float c = cos(a), s = sin(a);
  float b2 = float(b) * 0.05;
  return mat3(c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0 + b2 * 0.01);
}

vec3 bone_pos(int b) {
  float f = float(b);
  return vec3(sin(f * 0.31), cos(f * 0.57), f * 0.01);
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
  vec3 p = vec3(uv * 2.0 - 1.0, 0.0);
  vec3 nrm = vec3(0.0, 0.0, 1.0);
  int base = int(fract(uv.x * 7.0 + uv.y * 13.0) * 60.0);
  vec3 acc = vec3(0.0);
  vec3 nacc = vec3(0.0);
  float wsum = 0.0;
  for (int k = 0; k < 4; k++) {
    int b = base + k * 7;
    float w = 0.25 + 0.25 * fract(float(k) * 0.37);
    mat3 r = bone_rot(b);
    acc += (r * (p - bone_pos(b)) + bone_pos(b)) * w;
    nacc += (r * nrm) * w;
    wsum += w;
  }
  acc /= wsum;
  nacc = normalize(nacc);
  /* The skinned vertex is a few percent off its rest position: an unclamped
   * bone offset can push a vertex outside the viewport, which turns the case
   * into a fill-rate test instead of a vertex-shader test. */
  v_uv = uv;
  v_normal = nacc;
  gl_Position = vec4((uv * 2.0 - 1.0) + (acc.xy - (uv * 2.0 - 1.0)) * 0.02, 0.0, 1.0);
}
