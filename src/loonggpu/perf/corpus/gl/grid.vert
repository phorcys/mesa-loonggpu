#version 330 core
/* Shared vertex shader for the vertex-heavy cases: a grid of quads built from
 * gl_VertexID (6 vertices per cell, two triangles).  The fragment shader of
 * these cases is trivial so the measurement is the vertex side. */
uniform vec2 u_grid;
out vec2 v_uv;
out vec3 v_pos;
void main() {
  int id = gl_VertexID;
  int cell = id / 6;
  int corner = id - cell * 6;
  vec2 g = u_grid;
  int gx = int(g.x);
  vec2 c = vec2(float(cell - (cell / gx) * gx), float(cell / gx));
  vec2 off;
  if (corner == 0 || corner == 4) off = vec2(0.0, 0.0);
  else if (corner == 1) off = vec2(1.0, 0.0);
  else if (corner == 2 || corner == 5) off = vec2(0.0, 1.0);
  else off = vec2(1.0, 1.0);
  vec2 uv = (c + off) / g;
  v_uv = uv;
  v_pos = vec3(uv, 0.0);
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
