#version 450
/* The vertex stage the runner draws: a full-screen triangle built from
 * gl_VertexIndex, with the pixel position passed to the fragment stage as uv,
 * so the offline compiler (which requires declared varyings) can also take
 * these shapes. */
layout(location = 0) out vec2 uv;
void main() {
  vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
  uv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
