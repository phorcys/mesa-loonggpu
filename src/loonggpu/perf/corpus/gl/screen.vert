#version 330 core
/* Shared vertex shader for the fragment-heavy cases: one triangle covering the
 * whole viewport, uv in [0,1].  No vertex buffer is bound; the position comes
 * from gl_VertexID so the vertex side costs the same in every case and the
 * differences the harness measures belong to the fragment shader. */
out vec2 v_uv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  v_uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
